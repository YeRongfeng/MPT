from dataclasses import replace
import json

import numpy as np
import pytest
import torch
from scipy.interpolate import BSpline
from scipy.ndimage import label
from torch.nn import functional as F

from path_meanflow.config import CANONICAL_MAP_CONFIG as GRID, MAP_CONFIG, SAFETY_COST_CONFIG
from path_meanflow.geometry.boundary_path import _derivative_grid
from path_meanflow.geometry.bspline import create_bspline_basis_matrix
from path_meanflow.geometry.raster import path_pixels, polyline_cells
from path_meanflow.models.transformer import PathMeanFlowTransformer
from path_meanflow.perception.raster_inputs import build_masked_normal_input, erode_mask_for_vehicle
from path_meanflow.physics.derivatives import stable_analytic_curvature_violation
from path_meanflow.physics.safety_cost import differentiable_safety_cost
from path_meanflow.training.checkpoints import load_checkpoint, save_checkpoint
from path_meanflow.training.config import load_training_config
from path_meanflow.training.dataset import counterfactual_observation
from path_meanflow.training.stage2_mgda import counterfactual_pair_batch, stage2_forward, train_stage2


def test_curvature_soft_margin_has_gradient_below_limit():
    first = torch.tensor([[[2., 0.]]]).repeat(1, 600, 1)
    second = torch.tensor([[[0., 4.8]]]).repeat(1, 600, 1).requires_grad_()
    hard, _ = stable_analytic_curvature_violation(first, second, num_trajectory_points=600)
    soft, _ = stable_analytic_curvature_violation(
        first, second, curvature_limit=1.38, num_trajectory_points=600, softplus_beta=10.,
    )
    floor = 599 * SAFETY_COST_CONFIG.curvature_min_segment_meters
    signed_ratio = (2 * 4.8 - 1.38 * 8) / (1.38 * (8 + floor**3))
    torch.testing.assert_close(hard, torch.zeros_like(hard))
    torch.testing.assert_close(soft, F.softplus(torch.full_like(soft, 10 * signed_ratio)) / 10)
    assert torch.autograd.grad(soft.mean(), second)[0][..., 1].min() > 0


def _batch():
    rng = np.random.default_rng(29)
    normals = rng.normal(size=(2, 3, *GRID.map_shape)).astype(np.float32)
    visible = np.ones((2, *GRID.map_shape), dtype=bool)
    visible[:, :8, :] = False
    support = np.ones_like(visible)
    support[:, :, :6] = False
    mask = np.stack([erode_mask_for_vehicle(row, resolution=GRID.resolution) for row in visible]) * support
    seeds = torch.tensor([11, 37])
    encoded = [build_masked_normal_input(normals[i].transpose(1, 2, 0), mask[i], int(seeds[i])) for i in range(2)]
    start = torch.tensor([[-6., .1, 0.], [-6., -.1, 0.]])
    goal = torch.tensor([[6., .1, 0.], [6., -.1, 0.]])
    return dict(
        map=torch.from_numpy(np.stack(encoded)).permute(0, 3, 1, 2), mask=torch.from_numpy(mask),
        start_pose=start, goal_pose=goal, physical_start_pose=start, physical_goal_pose=goal,
        cost_map=torch.ones(2, *MAP_CONFIG.map_shape, MAP_CONFIG.yaw_bins),
        canonical_normals=torch.from_numpy(normals), canonical_visible=torch.from_numpy(visible),
        canonical_support=torch.from_numpy(support), canonical_elevation=torch.zeros_like(torch.from_numpy(mask)),
        mask_noise_seed=seeds,
    )


def _model():
    return PathMeanFlowTransformer(n_layers=1, n_heads=4, d_model=64, d_inner=128, dropout=0.).eval()


def test_stage2_dense_derivatives_change_only_training_curvature(monkeypatch):
    model = _model()
    batch = _batch()
    gen = torch.Generator().manual_seed(14)
    source = .1 * torch.randn(2, model.num_edges, 2, generator=gen)
    monkeypatch.setattr(model, "sample_one_step", lambda *args, **kwargs: source)
    old_config = load_training_config("configs/train/stage2_forest_mgda.yaml", "stage2")
    assert old_config.curvature_safe_limit is old_config.curvature_softplus_beta is old_config.curvature_num_points is None
    assert not old_config.counterfactual_pairing and not old_config.allow_stage2_warmstart

    baseline = stage2_forward(model, batch, "cpu", sources_per_context=1, source=source)
    unchanged = stage2_forward(model, batch, "cpu", sources_per_context=1, source=source, curvature_num_points=200)
    torch.testing.assert_close(baseline["task_cost"], unchanged["task_cost"], rtol=0, atol=0)
    dense = stage2_forward(model, batch, "cpu", sources_per_context=1, source=source,
                           curvature_safe_limit=1.38, curvature_softplus_beta=10., curvature_num_points=600)
    for field in ("forbidden_region", "stability", "curvature_violation_ratio"):
        torch.testing.assert_close(baseline["components"][field], dense["components"][field], rtol=0, atol=0)
    torch.testing.assert_close(baseline["curvature_audit"], dense["curvature_audit"], rtol=0, atol=0)
    assert dense["geometry"]["position"].shape[1] == 200

    controls = dense["geometry"]["control_points"].double()
    _, knots = create_bspline_basis_matrix(4, controls.shape[1])
    expected = BSpline(knots, controls.numpy(), 3, axis=1)
    first, second = model.curvature_training_derivatives(controls, 600)
    for order, derivative in enumerate((first, second), 1):
        np.testing.assert_allclose(derivative.numpy(), expected(np.linspace(0., 1., 600), nu=order), atol=1e-9)
    hits = _derivative_grid.cache_info().hits
    model.curvature_training_derivatives(controls, 600)
    assert _derivative_grid.cache_info().hits == hits + 1
    violation, speed = stable_analytic_curvature_violation(
        first.float(), second.float(), num_trajectory_points=600, curvature_limit=1.38, softplus_beta=10.,
    )
    floor = 599 * SAFETY_COST_CONFIG.curvature_min_segment_meters
    penalty = SAFETY_COST_CONFIG.short_segment_weight * F.relu(1.0 - speed / floor)
    expected_tail = (torch.log1p(violation) + penalty).topk(30, dim=1).values.mean(dim=1)
    torch.testing.assert_close(dense["components"]["curvature"], expected_tail, rtol=2e-4, atol=2e-5)


def test_dense_hinge_and_low_speed_gradient():
    poses = torch.tensor([[-1., 0., 0.], [1., 0., 0.]])
    path = torch.zeros(1, 200, 2)
    path[0, :, 0] = torch.linspace(-1., 1., 200)
    speed_floor = 599 * SAFETY_COST_CONFIG.curvature_min_segment_meters
    first = torch.zeros(2, 600, 2)
    first[..., 0] = 2.
    first[1, 235, 0] = 0.25 * speed_floor
    first.requires_grad_()
    second = torch.zeros_like(first)
    second[0, :, 1] = 5.2  # Curvature 1.30 with normal speed.
    second.requires_grad_()
    _, components = differentiable_safety_cost(
        path.expand(2, -1, -1), poses[0], poses[1],
        torch.ones(*MAP_CONFIG.map_shape, MAP_CONFIG.yaw_bins), MAP_CONFIG.cost_map_info(),
        analytic_curvature=torch.zeros(2, 200), analytic_yaw=torch.zeros(2, 200),
        curvature_derivatives=(first, second), curvature_limit=1.60, curvature_safe_limit=1.40,
        return_per_sample=True, return_components=True,
    )
    weight = SAFETY_COST_CONFIG.short_segment_weight
    torch.testing.assert_close(components["curvature"], torch.tensor([0., 0.75 * weight / 30]))
    first_grad, second_grad = torch.autograd.grad(components["curvature"].sum(), (first, second))
    assert torch.count_nonzero(first_grad[0]) == 0
    assert torch.count_nonzero(second_grad) == 0
    torch.testing.assert_close(first_grad[1, 235, 0], torch.tensor(-weight / (30 * speed_floor)))
    assert torch.count_nonzero(first_grad[1]) == 1


def test_counterfactual_pairs_share_sources_and_pixels(monkeypatch):
    batch = _batch()
    model = _model()
    captured = []

    def sample(maps, start, goal, source, *, return_state):
        assert return_state and not torch.is_grad_enabled()
        captured.append(source.clone())
        return torch.zeros_like(source)

    monkeypatch.setattr(model, "sample_one_step", sample)
    paired, sources, hits = counterfactual_pair_batch(
        model, batch, "cpu", sources_per_context=4, source_generator=torch.Generator().manual_seed(71),
        rng=np.random.default_rng(19), extra_clutter_prob=0.,
    )
    assert len(captured) == 1 and hits == 1.
    sources = sources.reshape(4, 4, model.num_edges, 2)
    assert torch.equal(sources[::2], sources[1::2])
    assert torch.equal(sources[::2].flatten(0, 1), captured[0])
    assert not torch.equal(sources[0], sources[2])
    for key in ("cost_map", "start_pose", "goal_pose", "physical_start_pose", "physical_goal_pose"):
        assert torch.equal(paired[key][::2], batch[key])
        assert torch.equal(paired[key][::2], paired[key][1::2])

    for i in range(2):
        clean, blocked = paired["mask"][2 * i:2 * i + 2]
        clean_map, blocked_map = paired["map"][2 * i:2 * i + 2]
        changed = clean != blocked
        assert changed.any() and (blocked <= clean).all()
        assert torch.equal(clean_map[:, ~changed], blocked_map[:, ~changed])
        endpoints = torch.stack([batch["start_pose"][i, :2], batch["goal_pose"][i, :2]]).numpy()
        cells, _ = polyline_cells(endpoints, GRID.map_shape, GRID.bounds, GRID.resolution)
        assert (np.asarray(blocked)[cells] == 0.).any()
        assert (np.asarray(clean)[cells] == 1.).all()
        connected, _ = label(blocked.numpy(), structure=np.ones((3, 3)))
        start, goal = connected[path_pixels(endpoints, GRID.map_shape, GRID.bounds, GRID.resolution)]
        assert start == goal != 0


def test_counterfactual_candidates_prefer_safe_then_maximum_clearance(monkeypatch):
    batch = _batch()
    model = _model()
    x = torch.linspace(-6., 6., 200)
    lanes = torch.tensor([-2., -1., 0., 1.])
    paths = torch.stack([torch.stack([x, torch.full_like(x, y)], dim=-1) for y in lanes])
    batch["mask"].fill_(1.)
    rows, _ = path_pixels(np.column_stack([np.zeros(4), lanes]), GRID.map_shape, GRID.bounds, GRID.resolution)
    _, col = path_pixels(np.zeros((1, 2)), GRID.map_shape, GRID.bounds, GRID.resolution)
    batch["mask"][0, rows[[0, 1, 3]], col[0]] = 0.
    batch["mask"][1, :, col[0]-2:col[0]+3] = 0.
    batch["mask"][1, rows[3], col[0]-2:col[0]+3] = 1.
    batch["mask"][1, rows[3], col[0]] = 0.
    monkeypatch.setattr(model, "sample_one_step", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "evaluate_trajectory_state", lambda *args: {"position": paths.repeat(2, 1, 1)})
    selected = []

    def observe(batch, index, path, rng, extra_clutter_prob):
        selected.append(path[0, 1])
        return batch["map"][index], batch["mask"][index], True

    monkeypatch.setattr("path_meanflow.training.stage2_mgda.counterfactual_observation", observe)
    args = dict(sources_per_context=4, source_generator=torch.Generator().manual_seed(71), extra_clutter_prob=0.5)
    counterfactual_pair_batch(model, batch, "cpu", rng=np.random.default_rng(19), **args)
    assert selected == [0., 1.]


def test_hybrid_counterfactual_batch(monkeypatch):
    batch = {key: value[[0, 1, 0]] for key, value in _batch().items()}
    model = _model()
    captured = []

    def sample(maps, start, goal, source, *, return_state):
        assert return_state and not torch.is_grad_enabled()
        captured.append(source.clone())
        return torch.zeros_like(source)

    monkeypatch.setattr(model, "sample_one_step", sample)

    def build(**kwargs):
        return counterfactual_pair_batch(
            model, batch, "cpu", sources_per_context=4, source_generator=torch.Generator().manual_seed(71),
            rng=np.random.default_rng(19), extra_clutter_prob=0., **kwargs,
        )

    hybrid, sources, hits = build(counterfactual_pairs_per_batch=1)
    assert sources.shape == (16, model.num_edges, 2)
    assert captured[0].shape == (4, model.num_edges, 2)
    assert hits == 1.
    assert torch.equal(sources[:4], sources[4:8]) and torch.equal(sources[:4], captured[0])
    assert not torch.equal(sources[8:12], sources[12:])
    for key, value in hybrid.items():
        assert value.shape == (4, *batch[key].shape[1:])
        assert torch.equal(value[[0, 2, 3]], batch[key])
    changed = hybrid["mask"][0] != hybrid["mask"][1]
    assert changed.any()
    assert torch.equal(hybrid["map"][0][:, ~changed], hybrid["map"][1][:, ~changed])

    full, full_sources, _ = build()
    assert full["map"].shape[0] == 6 and len(captured[1]) == 12
    assert torch.equal(full_sources.reshape(3, 2, 4, model.num_edges, 2)[:, 0].flatten(0, 1),
                       torch.cat((sources[:4], sources[8:])))


def test_extra_clutter_and_narrow_corridor_fallback_preserve_route():
    batch = _batch()
    endpoints = torch.stack([batch["start_pose"][0, :2], batch["goal_pose"][0, :2]]).numpy()
    args = (batch, 0, endpoints)
    _, single, hit = counterfactual_observation(*args, np.random.default_rng(19), 0.)
    _, cluttered, clutter_hit = counterfactual_observation(*args, np.random.default_rng(19), 1.)
    assert hit and clutter_hit and (cluttered <= single).all() and (cluttered < single).any()

    # Only the confined middle section lies on the selected arc interval.
    rows, cols = path_pixels(endpoints, GRID.map_shape, GRID.bounds, GRID.resolution)
    row = rows[0]
    visible = batch["canonical_visible"][0]
    visible.fill_(False)
    visible[row - 1:row + 2, cols[0] - 5:cols[1] + 6] = True
    visible[row + 1:row + 22, cols[1] - 14:cols[1] + 8] = True
    _, fallback, hit = counterfactual_observation(*args, np.random.default_rng(19), 1.)
    clean = erode_mask_for_vehicle(visible.numpy(), resolution=GRID.resolution)
    assert not hit and (fallback.numpy() < clean).any()
    cells, _ = polyline_cells(endpoints, GRID.map_shape, GRID.bounds, GRID.resolution)
    assert fallback.numpy()[cells].all()


@pytest.mark.parametrize("separate_output", [False, True], ids=["same-run", "separate-run"])
def test_stage2_resume_replays_data_and_pairing_streams(tmp_path, monkeypatch, separate_output):
    class TinyDataset:
        contexts = [("env", i) for i in range(8)]
        epoch_variant = 0

        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return len(self.contexts)

        def __getitem__(self, index):
            return dict(map=torch.tensor([10 * self.epoch_variant + index], dtype=torch.float32),
                        config_space_connected=index != 0)

    def load_model(metadata, device):
        linear = torch.nn.Linear(1, 1, bias=False)
        linear.load_state_dict(metadata["model_state_dict"])
        return linear.to(device)

    def step(model, batch, optimizer, device, *, source_generator, counterfactual_rng, **kwargs):
        noise = torch.rand(batch["map"].shape, generator=source_generator)
        clutter = counterfactual_rng.random()
        optimizer.param_groups[0]["momentum"] = 0.9
        optimizer.zero_grad()
        model(batch["map"] + noise).mean().mul(clutter).backward()
        optimizer.step()
        return dict(sampled=batch["map"].flatten().tolist(), noise=noise.flatten().tolist(), clutter=clutter)

    def validate(model, *args, return_snapshot=False, baseline_snapshot=None, **kwargs):
        scores = dict(task_cost=2. - model.weight.item(), safe_at_1=0., strict_valid_rate=0.)
        if return_snapshot:
            return scores, {"baseline": model.weight.item()}
        assert baseline_snapshot == {"baseline": 1.}
        return scores

    monkeypatch.setattr("path_meanflow.training.dataset.ForestDataset", TinyDataset)
    monkeypatch.setattr("path_meanflow.training.checkpoints.model_from_checkpoint", load_model)
    monkeypatch.setattr("path_meanflow.training.stage2_mgda.stage2_step", step)
    monkeypatch.setattr("path_meanflow.training.stage2_validation.validate_stage2", validate)
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.)
    prior = tmp_path / "stage1.pth"
    save_checkpoint(prior, model, {}, stage="stage1", observation="uav_survey",
                    safety_cost_config=SAFETY_COST_CONFIG.to_dict(),
                    stage1_environment_split={"train": ["env"], "validation": ["env"]})
    config = load_training_config("configs/train/stage2_forest_cf_curv_full.yaml", "stage2", dict(
        prior_checkpoint=str(prior), output=str(tmp_path / "full"), validation_contexts=1,
        max_updates=5, eval_every_updates=1, milestone_updates=(2, 5), optimizer_milestone_updates=(2, 5),
    ))
    train_stage2(config, "cpu")
    first_segment = replace(config, output=tmp_path / "first_segment", max_updates=2)
    train_stage2(first_segment, "cpu")
    source = first_segment.output / "step_2.pth"
    if separate_output:
        segment_artifacts = {path: path.read_bytes() for path in first_segment.output.iterdir()}
        recipe = "configs/train/stage2_forest_cf_curv_full.yaml"
        resumed = load_training_config(recipe, "stage2", dict(
            prior_checkpoint=str(prior), resume_checkpoint=str(source), output=str(tmp_path / "resumed"),
            validation_contexts=1, max_updates=5, eval_every_updates=1, milestone_updates=(4, 5),
            optimizer_milestone_updates=(5,),
        ))
        train_stage2(resumed, "cpu")
        assert {path: path.read_bytes() for path in first_segment.output.iterdir()} == segment_artifacts
        assert (first_segment.output / "stage2_best.pth").read_bytes() == (resumed.output / "stage2_best.pth").read_bytes()
        assert "optimizer_state_dict" not in load_checkpoint(resumed.output / "step_4.pth")
    else:
        resumed = replace(config, output=first_segment.output)
        train_stage2(resumed, "cpu", resume_checkpoint=source)

    full_history, resumed_history = [json.loads((run.output / "history.json").read_text())
                                     for run in (config, resumed)]
    assert full_history == resumed_history
    full, continued = [load_checkpoint(run.output / "step_5.pth") for run in (config, resumed)]
    assert full["stage2_global_update"] == continued["stage2_global_update"] == 5
    torch.testing.assert_close(full["optimizer_state_dict"], continued["optimizer_state_dict"], rtol=0, atol=0)
    for name in ("baseline_validation", "paired_baseline", "fixed_validation_indices", "stage1_environment_split",
                 "pairing_rng_state", "epoch", "epoch_batches_consumed"):
        assert full[name] == continued[name]
    for name in ("data_generator_state", "source_generator_state", "epoch_data_generator_state"):
        assert torch.equal(full[name], continued[name])
    torch.testing.assert_close(full["model_state_dict"], continued["model_state_dict"], rtol=0, atol=0)
