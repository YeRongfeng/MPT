import math
from contextlib import ExitStack

import pytest
import torch

from path_meanflow.physics.stability_map import compute_map_yaw_bins
from path_meanflow.inference.visible_gate import (_select, _support_margin, sample_batch_candidates,
                                     score_visible_candidates, select_with_visible_gate)
from path_meanflow.models.transformer import PathMeanFlowTransformer
from path_meanflow.config import CANONICAL_MAP_CONFIG as GRID, SAFETY_COST_CONFIG as SAFETY


def observation():
    image = torch.zeros(1, 4, *GRID.map_shape)
    image[:, 2:] = 1
    return image


def paths(xs):
    x = torch.tensor(xs, dtype=torch.float32).view(-1, 1).expand(-1, 200)
    return dict(position=torch.stack([x, torch.full_like(x, .1)], -1), yaw=torch.zeros_like(x))


def peaks(*values):
    return torch.tensor(values)[:, None].expand(-1, 1001)


def test_hidden_bytes_cannot_change_any_score_or_selection():
    image = observation()
    image[:, 3, :, 60:] = 0
    geo = paths([-.1, .1, 15.])
    geo['position'][0, :70, 0] = .01
    audit = peaks(1., .8, .5)
    initial = score_visible_candidates(image, geo, audit)
    assert initial['visible_points'].tolist() == [130, 0, 0]
    assert initial['mask_violation_count'].tolist() == [208, 598, 598]
    assert initial['vis_stab_ok'].tolist() == [True, False, False]
    for hidden in (1e30, -1e30, float('nan')):
        image[:, :3, :, 60:] = hidden
        current = score_visible_candidates(image, geo, audit)
        for key, value in current.items():
            assert value.isfinite().all() and torch.equal(value, initial[key]), key
        assert _select(current) == _select(initial)


def test_segment_third_catches_a_corner_between_visible_waypoints():
    image = observation()
    xy = torch.tensor([[-.015, .025]] * 100 + [[.047, -.028]] * 100)
    geo = dict(position=xy[None], yaw=torch.zeros(1, 200))
    baseline = score_visible_candidates(image, geo, peaks(.4))
    image[:, 3, 60, 60] = 0  # The [0, .2) x [0, .2) cell.
    score = score_visible_candidates(image, geo, peaks(.4))
    assert baseline['gate_all_ok'].item()
    assert score['visible_points'].item() == 200
    assert score['mask_violation_count'].item() == 1
    assert score['mask_violation_mean'].item() == pytest.approx(1 / 598)
    assert not score['mask_ok'].item() and not score['gate_all_ok'].item()
    for key in ('curv_ok', 'vis_min_stability', 'vis_stab_ok',
                'vis_stab_violation_max', 'vis_stab_violation_mean'):
        assert torch.equal(score[key], baseline[key])


def test_heading_stability_sign_and_metric_margin_in_rotated_frames():
    gen = torch.Generator().manual_seed(48)
    n = torch.randn(256, 3, generator=gen)
    n[:, 2] = n[:, 2].sign() * (.25 + n[:, 2].abs())
    n = torch.nn.functional.normalize(n)
    angles = -torch.pi + torch.arange(36) * (2 * torch.pi / 36)
    original = _support_margin(n[:, None], angles)
    reference = compute_map_yaw_bins(*n.T, yaw_bins=36)
    assert torch.equal(original > 0, reference.bool())
    # Independent Cartesian edge projection: cos/sin(beta) via normalized
    # (dot(heading, slope), nz * cross(slope, heading)) without angle wrapping.
    yaw = torch.rand(256, generator=gen) * 2 * math.pi - math.pi
    nx, ny, nz = (n.double() * n[:, 2:].sign()).T
    c, s = yaw.double().cos(), yaw.double().sin()
    dx, dy = -(nx*c + ny*s), nz*(ny*c - nx*s)
    scale = SAFETY.stability_h_meters * torch.hypot(nx, ny) / nz / torch.hypot(dx, dy)
    expected = torch.minimum(SAFETY.stability_b_meters - (dx*scale).abs(),
                             SAFETY.stability_a_meters - (dy*scale).abs()).float()
    for degrees in (0, 90, 137, -155):
        angle = math.radians(degrees)
        rot = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        rotated = torch.cat([n[:, :2] @ rot.T, n[:, 2:]], 1)
        margin = _support_margin(rotated, yaw + angle)
        torch.testing.assert_close(margin, expected, rtol=0, atol=4e-6)
        assert torch.equal(margin > 0, expected > 0)


def test_passing_ties_fallback_priority_and_single_candidate():
    image = observation()
    image[:, 0, :, :60] = .4
    geo = paths([-.1, .1, .3, .5])
    score = score_visible_candidates(image, geo, peaks(.3, .9, .4, .4))
    assert score['gate_all_ok'].all()
    assert _select(score) == (2, True)
    singleton = score_visible_candidates(image, paths([.3]), peaks(.4))
    assert _select(singleton) == (0, True)
    for key in singleton:
        torch.testing.assert_close(singleton[key], score[key][2:3])
    image[:, 3, :, 62:] = 0        # candidate 3 enters hidden space
    image[:, 0, :, :60] = 2.      # candidate 0 rolls
    score = score_visible_candidates(image, geo, peaks(.3, 2.2, 2., .1))
    assert not score['gate_all_ok'].any()
    assert _select(score) == (2, False)
    for i in range(4):
        only = {key: value[i:i+1] for key, value in score.items()}
        assert _select(only) == (0, only['gate_all_ok'][0])
    image[:, 3] = 0
    image[:, 3, :, 60] = 1
    geo['position'][1, :20, 0] = .1
    geo['position'][1, 20:, 0] = .5
    score = score_visible_candidates(image, geo, peaks(.3, 5., .5, .1))
    assert _select(score) == (1, False)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA required for device smoke test'))])
@torch.inference_mode()
def test_batched_forward_and_singleton_agree_with_stock_model(device):
    torch.manual_seed(21)
    model = PathMeanFlowTransformer(d_model=64, d_inner=128, n_heads=4, n_layers=1, map_norm='group',
                                    location_conditioning=True, location_raw_map=True, coordinate_scale=12.).eval().to(device)
    image = observation().to(device)
    start = torch.tensor([[-.3, 0., 1., 0.]], device=device)
    goal = torch.tensor([[.3, 0., 1., 0.]], device=device)
    noise = torch.randn(16, model.num_edges, 2, device=device)
    calls = []
    modules = [model.map_fe_block1, model.map_fe_block2, model.map_fe_block3, model.map_fe_block4,
               model.location_conditioner, model.dit_blocks[0]]
    with ExitStack() as stack:
        for module in modules:
            stack.callback(module.register_forward_pre_hook(lambda m, args: calls.append(len(args[0]))).remove)
        geo, audit = sample_batch_candidates(model, image, start, goal, noise)
    assert calls == [1, 1, 1, 1, 1, 16] and audit.shape == (16, 1001)
    s, g = start.expand(16,-1), goal.expand(16,-1)
    reference = model.sample_one_step(image.expand(16,-1,-1,-1), s, g, source_noise=noise, return_state=True)
    expected = model.evaluate_trajectory_state(reference, s, g)
    torch.testing.assert_close(geo['position'], expected['position'], atol=1e-5, rtol=1e-5)
    native_audit = model.audit_trajectory_state_curvature(reference, s, g)
    torch.testing.assert_close(audit, native_audit, atol=1e-4, rtol=3e-4)
    index, selected, passed, scores = select_with_visible_gate(model, image, start, goal, noise[:1])
    assert index == 0 and passed == scores['gate_all_ok'][0]
    torch.testing.assert_close(selected['position'], geo['position'][0], atol=1e-5, rtol=1e-5)
