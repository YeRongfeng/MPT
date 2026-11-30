import unittest
from types import SimpleNamespace

import torch

from grad_optimizer import privileged_planning_cost
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG
from posterior_pipeline import (
    DIRECT_COST_TRAINING_PROTOCOL_SEMANTICS,
    _direct_cost_config_from_args,
    _require_direct_cost_resume_protocol,
    _stage2_effective_safety_config,
    _stage2_physical_metadata,
)
from train_flow import build_parser, validate_args


class Stage2CurvatureOverrideTest(unittest.TestCase):
    def args(self, cap=None):
        argv = ['--workflow','stage2']
        if cap is not None:
            argv += ['--stage2_curvature_limit',str(cap)]
        return build_parser().parse_args(argv)

    def test_override_is_cost_only_and_records_effective_contract(self):
        args = self.args(2.1)
        validate_args(args)
        self.assertEqual(_stage2_effective_safety_config(args)['curvature_limit'],2.1)
        self.assertEqual(_stage2_physical_metadata(args)['privileged_cost_contract']['curvature']['curvature_limit'],2.1)
        self.assertEqual(SAFETY_COST_CONFIG.curvature_limit,1.6)

    def test_invalid_cap_or_stage1_override_is_rejected(self):
        for cap in [0., -1., float('nan'), float('inf')]:
            with self.assertRaises(ValueError):validate_args(self.args(cap))
        args = self.args(2.1); args.workflow='stage1'
        with self.assertRaises(ValueError):validate_args(args)

    def test_resume_cannot_silently_change_training_cap(self):
        args = self.args(2.1)
        checkpoint = dict(stage2_training_protocol_semantics=DIRECT_COST_TRAINING_PROTOCOL_SEMANTICS,
            stage2_optimizer='SGD', direct_cost_config=_direct_cost_config_from_args(args))
        _require_direct_cost_resume_protocol(checkpoint,args)
        with self.assertRaisesRegex(ValueError,'curvature_limit'):
            _require_direct_cost_resume_protocol(checkpoint,self.args())

    def test_curvature_between_caps_is_penalized_only_by_strict_cap(self):
        theta = torch.linspace(0.,1.,200)
        radius = 1/1.8
        xy = radius*torch.stack([theta.cos(),theta.sin()],-1)[None]
        first = radius*torch.stack([-theta.sin(),theta.cos()],-1)[None]
        second = -xy
        yaw = theta[None]+torch.pi/2
        curvature = torch.full((1,200),1.8)
        start = torch.tensor([[radius,0.,torch.pi/2]])
        goal = torch.cat([xy[:,-1],yaw[:,-1,None]],-1)
        costs = []
        field = torch.ones((*MAP_CONFIG.map_shape,36))
        for cap in [1.6,2.1]:
            _,components = privileged_planning_cost(xy,start,goal,field,MAP_CONFIG.cost_map_info(),
                analytic_yaw=yaw,analytic_curvature=curvature,
                analytic_first_derivative=first,analytic_second_derivative=second,
                curvature_limit=cap,return_per_sample=True,return_components=True)
            costs.append(float(components['curvature'][0]))
        self.assertGreater(costs[0],0.)
        self.assertEqual(costs[1],0.)


if __name__ == '__main__':
    unittest.main()
