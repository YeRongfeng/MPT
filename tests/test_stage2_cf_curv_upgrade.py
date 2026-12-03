import numpy as np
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
from path_meanflow.training.config import load_training_config
from path_meanflow.training.dataset import counterfactual_observation
from path_meanflow.training.stage2_mgda import counterfactual_pair_batch, stage2_forward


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
    violation, _ = stable_analytic_curvature_violation(
        first.float(), second.float(), num_trajectory_points=600, curvature_limit=1.38, softplus_beta=10.,
    )
    expected_tail = torch.log1p(violation).topk(30, dim=1).values.mean(dim=1)
    torch.testing.assert_close(dense["components"]["curvature"], expected_tail, rtol=2e-4, atol=2e-5)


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
