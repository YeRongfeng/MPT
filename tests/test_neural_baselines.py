import numpy as np
import pytest
import torch

from baselines import neural_baselines as neural
from path_meanflow.config import CANONICAL_MAP_CONFIG as GRID, MAP_CONFIG
from path_meanflow.inference.planner import CANONICALIZATION_SEMANTICS
from path_meanflow.models.transformer import PathMeanFlowTransformer


@pytest.fixture
def model():
    torch.manual_seed(27)
    return PathMeanFlowTransformer(
        n_layers=1, n_heads=4, d_model=32, d_inner=64, map_norm="group",
        location_conditioning=True, location_raw_map=True,
    ).eval()


@pytest.fixture
def observation():
    image = torch.zeros(1, 4, *GRID.map_shape)
    image[:, 2:] = 1
    start = torch.tensor([[-0.3, 0.0, 0.6, 0.8]])
    goal = torch.tensor([[0.3, 0.0, 0.8, -0.6]])
    return image, start, goal


@pytest.mark.parametrize("method,count", [
    ("det_spline_reg", 1), ("cfm_ode_nfe1", 1), ("cfm_ode_nfe20", 1),
    ("cfm_ode_nfe20", 16), ("spline_ddim_guidance", 1), ("spline_ddim_guidance", 16),
])
def test_sample_shape_and_boundary_lock(model, observation, method, count):
    image, start, goal = observation
    family, _, nfe = neural.METHODS[method]
    source = torch.randn(count, 22, 2)
    guided = family == "spline_ddim_guidance"
    state = neural.sample_states(
        model, image, start, goal, source, family=family, nfe=nfe,
        guidance=neural.VisibleSplineCost(image) if guided else None,
        eta=0.03 if guided else 0,
    )
    assert state.shape == (count, 22, 2)
    assert bool(state.isfinite().all())
    start, goal = start.expand(count, -1), goal.expand(count, -1)
    decoded = model.evaluate_trajectory_state(state, start, goal)
    assert decoded["control_points"].shape == (count, 26, 2)
    assert decoded["position"].shape == (count, 200, 2)
    assert model.audit_trajectory_state_curvature(state, start, goal).shape == (count, 1001)
    endpoints = torch.stack((start, goal), dim=1)
    torch.testing.assert_close(decoded["position"][:, [0, -1]], endpoints[..., :2] * model.coordinate_scale)
    torch.testing.assert_close(
        decoded["yaw"][:, [0, -1]], torch.atan2(endpoints[..., 3], endpoints[..., 2]),
        atol=1e-5, rtol=0,
    )


@torch.no_grad()
def test_cached_condition_matches_original_forward(model, observation):
    image, start, goal = observation
    source = torch.randn(16, 22, 2)
    cached = neural.CachedCondition(model, image, start, goal)
    for t in (1.0, 0.35):
        expected = model(
            image.expand(16, -1, -1, -1), source, source.new_full((16,), t),
            source.new_full((16,), t), start.expand(16, -1), goal.expand(16, -1),
        )
        torch.testing.assert_close(cached(source, t, t), expected, atol=3e-6, rtol=1e-5)


def test_guidance_ignores_hidden_normals_and_produces_gradients(model, observation):
    image, start, goal = observation
    center = GRID.grid_size // 2
    image[:, 3, center-3:center+3, center-3:center+3] = 0
    image[:, 1, :, center+3:] = 0.8
    altered = image.clone()
    altered[:, :3, center-3:center+3, center-3:center+3] = float("nan")
    state = torch.zeros(1, 22, 2, requires_grad=True)
    geometry = model.evaluate_trajectory_state(state, start, goal)
    audit = model.audit_trajectory_state_curvature(state, start, goal)
    cost = neural.VisibleSplineCost(image)(geometry, audit)
    altered_cost = neural.VisibleSplineCost(altered)(geometry, audit)
    torch.testing.assert_close(cost, altered_cost)
    grad, = torch.autograd.grad(cost.sum(), state, retain_graph=True)
    altered_grad, = torch.autograd.grad(altered_cost.sum(), state)
    assert bool(grad.isfinite().all())
    assert grad.norm() > 0
    torch.testing.assert_close(grad, altered_grad)


@pytest.mark.parametrize("count", [1, 16])
def test_world_plan_uses_visible_task_and_locks_endpoints(model, monkeypatch, count):
    class VisibleTask:
        path_id = 7
        start = np.array([-2, -1, 0.45], dtype=np.float32)
        goal = np.array([3, 2, -0.30], dtype=np.float32)
        mask = np.ones(MAP_CONFIG.map_shape, dtype=np.float32)
        visible_normals = np.broadcast_to(
            np.array([0, 0, 1], dtype=np.float32), (*MAP_CONFIG.map_shape, 3),
        )

    metadata = {
        "baseline_family": "spline_ddim_guidance",
        "canonicalization_semantics": CANONICALIZATION_SEMANTICS,
    }
    monkeypatch.setattr(neural, "_load_model", lambda *_: (model, metadata))
    task = VisibleTask()
    plan = neural.plan_neural_baseline(
        task, method="spline_ddim_guidance", source_seed=3, eta=0.03, device="cpu", count=count,
    )
    assert plan["num_candidates"] == count
    if count == 16:
        assert plan["found"] == (plan["gate_passed_count"] > 0)
        if not plan["found"]:
            assert plan["failure_reason"] == "visible_gate_rejected"
            assert plan["path"] is None
            return
    assert plan["found"]
    assert plan["path"].shape == (200, 3)
    assert plan["curvature_audit"].shape == (1001,)
    np.testing.assert_allclose(plan["path"][[0, -1]], [task.start, task.goal], atol=1e-5)
