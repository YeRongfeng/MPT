import unittest

import torch

from stage2_pmta_training import (
    _frozen_flow_segment,
    _frozen_model_state,
    _pmta_costates,
    _pmta_mgda_update,
)
from posterior_pipeline import _sample_meanflow_euler_state
from train_flow import build_parser, validate_args


class _LinearFlow(torch.nn.Module):
    def __init__(self, scale=0.25):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(float(scale)))

    def project_zero_sum(self, state):
        return state

    def forward(
        self,
        map_input,
        noisy_path,
        timestep,
        timestep_r,
        start_pose,
        goal_pose,
    ):
        del map_input, timestep_r, start_pose, goal_pose
        velocity = self.scale * noisy_path
        return noisy_path - timestep[:, None, None] * velocity

    def get_velocity(
        self,
        state,
        t,
        r,
        map_input,
        start_pose,
        goal_pose,
    ):
        batch = state.shape[0]
        timestep = torch.full(
            (batch,), t, dtype=state.dtype, device=state.device
        )
        timestep_r = torch.full_like(timestep, r)
        prediction = self.forward(
            map_input,
            state,
            timestep,
            timestep_r,
            start_pose,
            goal_pose,
        )
        return self.project_zero_sum((state - prediction) / t)


class Stage2PMTARandomIntervalTests(unittest.TestCase):
    def test_meanflow_euler_uses_exact_requested_nfe(self):
        model = _LinearFlow(scale=0.25)
        source = torch.tensor([[[0.7, -0.3]]])
        unused_map = torch.zeros(1, 1, 1, 1)
        unused_pose = torch.zeros(1, 4)

        for nfe in (1, 2, 5):
            sampled = _sample_meanflow_euler_state(
                model,
                unused_map,
                source,
                unused_pose,
                unused_pose,
                nfe=nfe,
            )
            expected = source * (1.0 - 0.25 / nfe) ** nfe
            self.assertTrue(torch.allclose(sampled, expected, atol=1e-6))

        with self.assertRaisesRegex(ValueError, "nfe must be at least 1"):
            _sample_meanflow_euler_state(
                model,
                unused_map,
                source,
                unused_pose,
                unused_pose,
                nfe=0,
            )

    def test_frozen_flow_vjp_matches_euler_jacobian(self):
        model = _LinearFlow(scale=0.25)
        xt = torch.tensor([[[0.7, -0.3]]], requires_grad=True)
        t = torch.tensor([0.4])
        zero = torch.zeros_like(t)
        unused_map = torch.zeros(1, 1, 1, 1)
        unused_pose = torch.zeros(1, 4)
        steps = 3
        x0 = _frozen_flow_segment(
            model,
            _frozen_model_state(model),
            unused_map,
            xt,
            t,
            zero,
            unused_pose,
            unused_pose,
            steps=steps,
            checkpoint_steps=False,
        )
        component = 0.5 * x0.square().flatten(start_dim=1).sum(dim=1)
        components = {
            "forbidden_region": component,
            "stability": 2.0 * component,
            "curvature": 3.0 * component,
        }
        endpoint_gradients, costates = _pmta_costates(
            x0, xt, components
        )
        delta = float((zero - t) / steps)
        jacobian = (1.0 + delta * float(model.scale.detach())) ** steps
        for multiplier, endpoint_gradient, costate in zip(
            (1.0, 2.0, 3.0), endpoint_gradients, costates
        ):
            expected_endpoint = multiplier * x0.detach()
            expected_costate = jacobian * expected_endpoint
            self.assertTrue(
                torch.allclose(endpoint_gradient, expected_endpoint, atol=1e-6)
            )
            self.assertTrue(
                torch.allclose(costate, expected_costate, atol=1e-6)
            )

    def test_pmta_mgda_installs_finite_combined_gradient(self):
        model = torch.nn.Linear(2, 2, bias=False)
        state = torch.tensor([[1.0, -2.0], [0.5, 0.25]])
        induced = model(state).reshape(2, 1, 2)
        costates = (
            torch.tensor([[[1.0, 0.0]], [[0.5, 0.0]]]),
            torch.tensor([[[0.0, 1.0]], [[0.0, -1.0]]]),
            torch.tensor([[[-1.0, 0.5]], [[0.25, 1.0]]]),
        )
        metrics = _pmta_mgda_update(model, induced, costates)
        alpha_sum = (
            metrics["alpha_F"]
            + metrics["alpha_S"]
            + metrics["alpha_K"]
        )
        self.assertAlmostEqual(alpha_sum, 1.0, places=8)
        self.assertIsNotNone(model.weight.grad)
        self.assertTrue(bool(torch.isfinite(model.weight.grad).all()))

    def test_parser_rejects_pmta_without_mgda(self):
        args = build_parser().parse_args(
            [
                "--workflow",
                "stage2",
                "--stage2_objective",
                "pmta_random_interval",
                "--no-stage2_use_mgda",
            ]
        )
        with self.assertRaisesRegex(ValueError, "stage2_use_mgda"):
            validate_args(args)


if __name__ == "__main__":
    unittest.main()
