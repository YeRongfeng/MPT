"""Document a production-loss endpoint counterexample, zero optimizer steps."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from posterior_pipeline import meanflow_transport_loss


class ConstantPrediction(nn.Module):
    coordinate_scale = 12.

    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(0.))

    @staticmethod
    def project_zero_sum(value):
        return value

    @staticmethod
    def sample_timesteps(count, device, generator=None):
        return torch.full((count,), .5, device=device)

    def forward(self, image, state, t, r, start, goal):
        return self.value.expand_as(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model = ConstantPrediction()
    source = torch.randn(8, 22, 2, generator=torch.Generator().manual_seed(7))
    target = torch.ones_like(source)
    image = torch.zeros(8, 4, 4, 4)
    start = torch.zeros(8, 3)
    goal = torch.tensor([[1., 0., 0.]]).repeat(8, 1)
    rows = []
    for probability, label in ((1., 'all_t1_r0'), (0., 'all_t_equals_r_0p5')):
        loss, terms = meanflow_transport_loss(model, image, start, goal, source, target,
            'cpu', endpoint_probability=probability,
            generator=torch.Generator().manual_seed(9))
        gradient = float(torch.autograd.grad(loss, model.value)[0])
        rows.append(dict(case=label, flow_loss=float(terms['flow']),
            endpoint_mse=float(terms['endpoint']), total_loss=float(loss.detach()),
            total_parameter_gradient=gradient,
            flow_parameter_gradient=gradient-(-.5)))
    assert rows[0]['flow_loss'] < 1e-8 and rows[0]['endpoint_mse'] == 1.
    assert rows[1]['flow_loss'] > 3.9
    result = dict(evidence_label='analytic_toy_production_loss_behavior_not_planning_performance',
        optimizer_updates=0, network_output=0., target=1., results=rows,
        limitation='Tests the r=0 part only; full production loss also contains random intervals and endpoint MSE.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
