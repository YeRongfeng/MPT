"""CPU regression and gradient-health checks for the opt-in training objectives."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

import posterior_pipeline as pp
from baselines.path_meanflow import load_path_meanflow
from deployment.export_bundle import export
from deployment.inference import load_inference_model
from dit.Models import PathMeanFlowTransformer
from train_flow import build_parser, validate_args


def seeded(seed=29):
    return torch.Generator().manual_seed(seed)


def test_v2_time_distribution_and_reproducibility():
    t, r = pp._sample_flow_v2_interval(32768, "cpu", seeded())
    repeated = pp._sample_flow_v2_interval(len(t), "cpu", seeded())
    assert all(torch.equal(x, y) for x, y in zip((t, r), repeated))
    endpoint = (t == 1) & (r == 0)
    anchor = t == r
    strict = ~(endpoint | anchor)
    assert (t >= .05).all() and (t <= 1).all()
    assert (r[strict] >= .05).all() and (r[strict] < t[strict]).all()
    for group, expected in ((endpoint, .25), (anchor, .25), (strict, .5)):
        assert group.float().mean().item() == pytest.approx(expected, abs=.01)
    anchor_logits = torch.logit(t[anchor])
    assert anchor_logits.mean().item() == pytest.approx(-.4, abs=.04)
    assert anchor_logits.std().item() == pytest.approx(1, abs=.04)


class TimeProbe(nn.Module):
    """u = -scale * image / denominator, with one deliberately tiny legacy t."""
    coordinate_scale = 12.

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.))

    @staticmethod
    def sample_timesteps(n, device, generator=None):
        times = torch.rand(n, device=device, generator=generator)
        times[0] = 1e-5
        return times

    @staticmethod
    def project_zero_sum(state):
        return state

    def forward(self, image, state, t, r, start, goal):
        return state + self.scale * image


def probe_batch():
    image = torch.full((32, 1, 1), .1)
    image[0] = 10.
    pose = torch.zeros(len(image), 3)
    state = torch.zeros(len(image), 1, 2)
    return image, pose, pose, state, state, "cpu"


@pytest.mark.parametrize("v2", [False, True])
def test_loss_and_gradient_match_closed_form(v2):
    model = TimeProbe()
    batch = probe_batch()
    loss, terms = pp.meanflow_transport_loss(
        model, *batch, flow_v2=v2, endpoint_probability=0., endpoint_loss_weight=.5, generator=seeded())
    loss.backward()
    # Independent analytic JVP (the derivative of -scale * image / t).
    n = len(batch[0])
    gen = seeded()
    if v2:
        t, r = pp._sample_flow_v2_interval(n, "cpu", gen)
        denom, limit, endpoint_weight = t, 10., .5
    else:
        a, b = (model.sample_timesteps(n, "cpu", gen) for _ in range(2))
        t, r = torch.maximum(a, b), torch.minimum(a, b)
        denom, limit, endpoint_weight = t + 1e-5, 5., .25
    image = batch[0].flatten()
    velocity = -image / denom
    derivative = (image / denom.square()).clamp(-limit, limit)
    induced = velocity + (t - r) * derivative
    mse = induced.square()
    weight = (mse + 1.).pow(-.75) if v2 else torch.ones_like(mse)
    endpoint = image.square().mean()
    torch.testing.assert_close(terms["endpoint"], endpoint)
    torch.testing.assert_close(terms["flow"], (weight * mse).mean())
    torch.testing.assert_close(loss.detach(), (weight * mse).mean() + endpoint_weight * endpoint)
    expected_grad = (2 * weight * induced * velocity).mean() + 2 * endpoint_weight * endpoint
    torch.testing.assert_close(model.scale.grad, expected_grad)
    if v2:
        assert not terms["raw_flow_mse"].requires_grad
        torch.testing.assert_close(terms["raw_flow_mse"], mse.mean())
    else:
        assert "raw_flow_mse" not in terms


@pytest.mark.parametrize("mse", [0., .01, .1, .3, 1., 100.])
def test_v2_does_not_amplify_per_sample_error(mse):
    model = TimeProbe()
    image, start, goal, source, target, device = probe_batch()
    image = torch.full_like(image, mse ** .5)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pp, "_sample_flow_v2_interval",
                      lambda n, device, generator: (torch.ones(n), torch.ones(n)))
        _, terms = pp.meanflow_transport_loss(
            model, image, start, goal, source, target, device, flow_v2=True)
    assert terms["raw_flow_mse"].item() == pytest.approx(mse)
    assert 0 <= terms["flow"] <= terms["raw_flow_mse"]
    if mse == 100.:
        assert terms["flow"] / terms["raw_flow_mse"] < .04


def test_small_time_outlier_preclip_gradient(capsys):
    batch = probe_batch()
    norms = []
    for v2 in (False, True):
        model = TimeProbe()
        loss, _ = pp.meanflow_transport_loss(
            model, *batch, flow_v2=v2, endpoint_probability=0., generator=seeded())
        loss.backward()
        norms.append(model.scale.grad.norm().item())
    assert norms[0] > 1e8 and 0 < norms[1] < 10
    with capsys.disabled():
        print(f"\nSynthetic pre-clip gradient norm: legacy={norms[0]:.6g}, v2={norms[1]:.6g}")


def model_config():
    return dict(n_layers=1, n_heads=2, d_model=64, d_inner=128, dropout=.1, map_channels=4,
                coordinate_scale=12., map_norm="group", location_conditioning=True, location_raw_map=True)


def test_map_jvp_and_meanflow_gradients(monkeypatch):
    torch.manual_seed(1140)
    model = PathMeanFlowTransformer(**model_config()).train()
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
    assert model.location_conditioner.classifier[0].in_channels == 30
    image = torch.randn(2, 4, 120, 120)
    features = torch.randn(2, 16, 30, 30)
    start = torch.tensor([[-.5, 0., 1., 0.]]).repeat(2, 1)
    goal = torch.tensor([[.5, 0., 1., 0.]]).repeat(2, 1)

    # Hold the pooled image fixed so only the raw 0.2 m branch can carry this tangent.
    logits, tangent = torch.func.jvp(
        lambda raw: model.location_conditioner(features, start, goal, 22, raw_map=raw)[1],
        (image,), (torch.ones_like(image),))
    assert logits.shape == (2, 60, 48)
    assert tangent.isfinite().all() and tangent.norm() > 0

    def unexpected_bn_call(*args, **kwargs):
        pytest.fail("The GroupNorm model took the BatchNorm buffer path")
    monkeypatch.setattr(pp, "functional_call", unexpected_bn_call)
    source = torch.randn(2, 22, 2)
    target = torch.randn_like(source)
    poses = torch.tensor([[-5., 0., .3], [-4., 0., .2]])
    # One ordinary CPU update opens the DiT's zero-initialized residual gates.
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    for step in range(2):
        optimizer.zero_grad()
        loss, terms = pp.meanflow_transport_loss(
            model, image, poses, -poses, source, target, "cpu", flow_v2=True, generator=seeded(step))
        loss.backward()
        assert model.training and terms["raw_flow_mse"].isfinite()
        if step == 0:
            optimizer.step()
    for module in (model.location_conditioner, model.map_fe_block1, model.map_fe_block2,
                   model.map_fe_block3, model.map_fe_block4):
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and g.isfinite().all() for g in grads)
        assert sum(g.square().sum() for g in grads) > 0
    assert model.location_conditioner.classifier[0].weight.grad[:, -4:].norm() > 0


def test_group_count_for_non_divisible_width():
    model = PathMeanFlowTransformer(**dict(model_config(), d_model=96))
    assert (model.map_fe_block1[1].num_channels, model.map_fe_block1[1].num_groups) == (12, 6)
    with pytest.raises(ValueError, match="map_norm"):
        PathMeanFlowTransformer(map_norm="other")


def test_checkpoint_stage2_baseline_and_portable_bundle(tmp_path, monkeypatch):
    from baselines import path_meanflow
    monkeypatch.setattr(path_meanflow, "_MODEL_CACHE", {})
    config = model_config()
    model = PathMeanFlowTransformer(**config).eval()
    source = tmp_path / "stage1.pth"
    pp.save_checkpoint(source, model, config, representation_semantic_version=pp.REPRESENTATION_SEMANTIC_VERSION)
    loaded, loaded_args, _ = pp.load_model(source, "cpu")
    assert all(loaded_args[k] == v for k, v in config.items())
    stage2 = tmp_path / "stage2.pth"
    args = build_parser().parse_args(["--workflow", "stage2", "--stage2_mgda_normalize"])
    pp._save_direct_cost_checkpoint(
        stage2, loaded, loaded_args, torch.optim.SGD(loaded.parameters(), lr=1e-5), args,
        epoch=0, global_update=0, validation_metrics={}, best_validation_key=(), train_metrics={},
        source_generator=seeded(), data_generator=seeded(), source_checkpoint=source,
        stage1_environment_split=None, environment_split={}, validation_indices=[],
        baseline_validation_metrics={}, baseline_snapshot={}, include_optimizer_state=True)
    inference, checkpoint = load_inference_model(stage2, "cpu")
    pp._require_direct_cost_resume_protocol(checkpoint, args)
    assert checkpoint["stage2_mgda_normalize"] and checkpoint["direct_cost_config"]["mgda_normalize"]
    args.stage2_mgda_normalize = False
    with pytest.raises(ValueError, match="mgda_normalize"):
        pp._require_direct_cost_resume_protocol(checkpoint, args)
    del checkpoint["stage2_mgda_normalize"]
    with pytest.raises(ValueError, match="mgda_normalize"):
        pp._require_direct_cost_resume_protocol(checkpoint, args)
    del checkpoint["direct_cost_config"]["mgda_normalize"]
    pp._require_direct_cost_resume_protocol(checkpoint, args)
    baseline, _, _ = load_path_meanflow(str(stage2), device="cpu")
    bundle = tmp_path / "bundle"
    manifest = export(stage2, bundle)
    assert manifest["model_args"] == loaded_args

    image = torch.randn(1, 4, 120, 120)
    z = torch.randn(1, 22, 2)
    pose = torch.tensor([[.4, 0., 1., 0.]])
    inputs = (image, z, torch.ones(1), torch.zeros(1), -pose, pose)
    with torch.no_grad():
        expected = model(*inputs)
        for restored in (loaded.eval(), inference, baseline):
            torch.testing.assert_close(restored(*inputs), expected, rtol=0, atol=0)
    # Import sources in the exported directory in a fresh process.
    torch.save((inputs, expected), tmp_path / "case.pth")
    check = """
from deployment.inference import load_inference_model
import torch
model, _ = load_inference_model('models/path_meanflow.pth', 'cpu')
inputs, expected = torch.load('../case.pth', weights_only=True)
with torch.no_grad():
    torch.testing.assert_close(model(*inputs), expected, rtol=0, atol=0)
"""
    subprocess.run([sys.executable, "-c", check], cwd=bundle, env={**os.environ, "PYTHONPATH": ""}, check=True)


def test_historical_checkpoint_if_available():
    path = (Path(__file__).resolve().parents[1] / "data" /
            "path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105" / "stage1_best.pth")
    if not path.is_file():
        pytest.skip("Historical yaw-v5 checkpoint unavailable")
    model, config, _ = pp.load_model(path, "cpu")
    assert config["map_norm"] == "batch" and config["location_raw_map"] is False
    assert isinstance(model.map_fe_block1[1], nn.BatchNorm2d)


def mgda(gradients, normalize, *, scout=False, costs=(1., 1., 1.)):
    model = nn.Linear(3, 1, bias=False, dtype=gradients.dtype)
    with torch.no_grad():
        model.weight.zero_()
    components = {key: cost + model(g) for (_, key), g, cost in zip(pp.DIRECT_COST_MGDA_COMPONENTS, gradients, costs)}
    details = pp._direct_cost_mgda_update(model, dict(components=components, scout_active_violation_mgda=scout),
                                          "cpu", normalize_gradients=normalize, return_geometry=True)
    return model.weight.grad.flatten(), details


def test_mgda_scale_imbalance_and_common_descent():
    # Three equally separated unit directions (pairwise cosine 0.2).
    cosine = .8 * torch.eye(3, dtype=torch.float64) + .2
    norms = torch.tensor([.01, 1., 100.], dtype=torch.float64)
    gradients = norms[:, None] * torch.linalg.cholesky(cosine)
    _, raw = mgda(gradients, False)
    assert raw["alpha_F"] >= .999
    direction, unit = mgda(gradients, True)
    assert unit["normalized_gradients"] and unit["raw_grad_norms"] == pytest.approx(norms.tolist())
    torch.testing.assert_close(unit["normalized_gram"], cosine)
    assert unit["alpha"] == pytest.approx([1 / 3] * 3)
    torch.testing.assert_close(direction, (gradients / norms[:, None]).mean(dim=0))
    assert unit["combined_norm"] == pytest.approx(direction.norm().item())
    dots = gradients @ direction
    assert (dots > 0).all()
    assert [unit[f"mgda_dot_{key}"] for key in "FSK"] == pytest.approx(dots.tolist())


@pytest.mark.parametrize("norm,expected", [(10., 1), (1e-13, 0), (0., 0)])
def test_mgda_single_and_zero(norm, expected):
    gradients = torch.diag(torch.tensor([0., norm, 0.]))
    direction, details = mgda(gradients, True)
    assert details["alpha"] == (0., expected, 0.)
    assert details["combined_norm"] == expected
    assert direction.tolist() == [0., expected, 0.]
    direction, details = mgda(torch.eye(3), True, scout=True, costs=(0., 1., 0.))
    assert details["alpha"] == (0., 1., 0.) and direction.tolist() == [0., 1., 0.]


def test_cli_and_stage1_resume_contract():
    parser = build_parser()
    args = parser.parse_args([])
    validate_args(args)
    assert not (args.stage1_flow_v2 or args.stage1_location_raw_map or args.stage2_mgda_normalize)
    assert args.stage1_endpoint_weight == .25 and args.map_norm == "batch"
    for flags in (["--stage1_location_raw_map"], ["--no-stage2_use_mgda", "--stage2_mgda_normalize"],
                  ["--stage1_flow_v2", "--stage1_endpoint_weight", "-1"]):
        with pytest.raises(ValueError):
            validate_args(parser.parse_args(flags))
    old = dict(mask_noise_mode="legacy_random", endpoint_curvature_weight=0.)
    expected = dict(old, flow_v2=False, endpoint_loss_weight=.25)
    for checkpoint in ({}, {"stage1_objective_config": old}):
        pp._require_stage1_objective(checkpoint, expected)
        with pytest.raises(ValueError, match="objective"):
            pp._require_stage1_objective(checkpoint, dict(expected, flow_v2=True))
    new = dict(expected, flow_v2=True, endpoint_loss_weight=.5)
    old_v2 = new.copy()
    new["flow_v2_adaptive_c"] = 1.0
    for incompatible in (old_v2, dict(old_v2, flow_v2_adaptive_c=.01)):
        with pytest.raises(ValueError, match="objective"):
            pp._require_stage1_objective({"stage1_objective_config": incompatible}, new)
    pp._require_stage1_objective({"stage1_objective_config": new}, new)
    with pytest.raises(ValueError, match="objective"):
        pp._require_stage1_objective({"stage1_objective_config": new}, dict(new, endpoint_loss_weight=.25))
