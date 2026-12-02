"""Regression for BN running-stat mutation between MF forward and backward."""
import copy
import unittest

import torch
from torch import nn

from posterior_pipeline import meanflow_transport_loss


class _MapConditionedModel(nn.Module):
    coordinate_scale = 12.0

    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(2, 2, 1)
        self.bn = nn.BatchNorm2d(2, momentum=0.5)

    @staticmethod
    def project_zero_sum(state):
        return state

    @staticmethod
    def sample_timesteps(batch_size, device, generator=None):
        return 0.2 + 0.6 * torch.rand(
            batch_size, device=device, generator=generator
        )

    def forward(self, image, state, t, r, start, goal):
        features = self.bn(self.encoder(image)).mean(dim=(2, 3))
        return 0.2 * state + features[:, None, :]


class MeanFlowBatchNormBackwardTests(unittest.TestCase):
    def test_endpoint_bn_update_preserves_meanflow_gradient(self):
        torch.manual_seed(20261024)
        model = _MapConditionedModel().train()
        reference = copy.deepcopy(model)
        # In eval mode this still uses the saved running statistics; in train
        # mode endpoint output uses batch statistics but cannot mutate buffers.
        reference.bn.track_running_stats = False
        image = torch.randn(4, 2, 3, 3) * 3.0 + 4.0
        source = torch.randn(4, 4, 2)
        target = torch.randn_like(source)
        poses = torch.zeros(4, 3)
        before_mean = model.bn.running_mean.clone()
        before_var = model.bn.running_var.clone()

        def evaluate(network):
            loss, terms = meanflow_transport_loss(
                network, image, poses, poses, source, target, 'cpu',
                generator=torch.Generator().manual_seed(20261024),
            )
            gradients = torch.autograd.grad(loss, tuple(network.parameters()))
            return loss.detach(), terms, gradients

        loss, terms, gradients = evaluate(model)
        expected_loss, expected_terms, expected_gradients = evaluate(reference)
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        for key in ('flow', 'endpoint'):
            torch.testing.assert_close(terms[key], expected_terms[key], rtol=0, atol=0)
        # The fix must retain the normal, single endpoint BN update.
        self.assertTrue(model.training)
        self.assertEqual(int(model.bn.num_batches_tracked), 1)
        self.assertFalse(torch.equal(model.bn.running_mean, before_mean))
        self.assertFalse(torch.equal(model.bn.running_var, before_var))
        for gradient, expected in zip(gradients, expected_gradients):
            torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
