import unittest

import numpy as np
import torch
from scipy.interpolate import BSpline

from dit.Models import PathMeanFlowTransformer
from dit.terrain_location import RouteLocationConditioner, TerrainLocationDecoder


class Stage1JointLocation(unittest.TestCase):
    def test_route_preserving_update_matches_original_imitation_gradient(self):
        import posterior_pipeline as pp
        args = dict(n_layers=1, n_heads=2, d_model=64, d_inner=128,
                    map_channels=4, coordinate_scale=12., location_conditioning=True)
        torch.manual_seed(82)
        route = PathMeanFlowTransformer(**args).train()
        torch.manual_seed(82)
        joint = PathMeanFlowTransformer(**args, trajectory_decoder="joint_ends_v1").train()
        image, source, target = torch.randn(2,4,120,120), torch.randn(2,22,2), torch.randn(2,22,2)
        start = torch.tensor([[-5., 0., .6], [-4., 0., .2]])
        goal = torch.tensor([[5., 0., -.4], [4., 0., .7]])
        for model, preserve in ((route, False), (joint, True)):
            torch.manual_seed(91)
            loss, terms = pp.meanflow_transport_loss(model,image,start,goal,source,target,"cpu",
                        generator=torch.Generator().manual_seed(39), location_weight=.1,
                        adjacent_curvature_weight=float(preserve), preserve_route=preserve)
            loss.backward()
            pp.clip_stage1_gradients(model, preserve_route=preserve)
            if preserve:
                self.assertGreater(terms["end_motion"].item(),0.)
                self.assertGreater(model.terrain_decoder.end.adjust[-1].weight.grad.norm().item(),0.)
        for name, p in route.named_parameters():
            torch.testing.assert_close(p.grad, joint.get_parameter(name).grad)

    def test_adjacent_loss_uses_physical_curvature_on_both_ends(self):
        decoder = TerrainLocationDecoder(joint_ends=True)
        x = torch.linspace(0, 5, 26)
        cp = torch.stack((x, torch.zeros_like(x)), dim=1).unsqueeze(0)
        self.assertEqual(float(decoder.end.adjacent_curvature_loss(cp)), 0.)
        cp[:, 4, 1] = 1
        cp.requires_grad_()
        loss = decoder.end.adjacent_curvature_loss(cp)
        self.assertGreater(loss.item(), 0.)
        torch.testing.assert_close(decoder.end.adjacent_curvature_loss(cp.flip(1)), loss)
        self.assertLess(decoder.end.adjacent_curvature_loss(2*cp).item(), loss.item())
        loss.backward()
        self.assertTrue(cp.grad.isfinite().all() and cp.grad.norm() > 0)

    def test_joint_ends_train_and_sample_the_same_constrained_curve(self):
        args = dict(n_layers=1, n_heads=2, d_model=64, d_inner=128,
                    map_channels=4, coordinate_scale=12., location_conditioning=True)
        torch.manual_seed(43)
        original = PathMeanFlowTransformer(**args).eval()
        torch.manual_seed(43)
        joint = PathMeanFlowTransformer(**args, trajectory_decoder="joint_ends_v1").eval()
        for name, p in original.named_parameters():
            torch.testing.assert_close(joint.get_parameter(name), p, rtol=0, atol=0)
        self.assertTrue(all(p.requires_grad for p in joint.parameters()))
        image = torch.randn(2, 4, 120, 120)
        z = torch.randn(2, 22, 2)
        start = torch.tensor([[-.5, 0., 0., 1.]]).repeat(2, 1)
        goal = torch.tensor([[.5, 0., 1., 0.]]).repeat(2, 1)
        one, zero = torch.ones(2), torch.zeros(2)
        raw = original(image, z, one, zero, start, goal)
        trained, features = joint(image, z, one, zero, start, goal, return_features=True)
        sampled = joint.sample_pmf_onestep(image, start, goal, source_noise=z, return_residual=True)
        torch.testing.assert_close(trained, sampled)
        self.assertIn("location_logits", features)
        before = original.decode_path_coordinates(raw, start, goal) * 12
        after = joint.decode_path_coordinates(trained, start, goal) * 12
        fixed = [0, 1, 24, 25]
        torch.testing.assert_close(before[:, fixed], after[:, fixed])
        torch.testing.assert_close(after, joint.terrain_decoder.end(joint.terrain_decoder.geom(before)),
                                   atol=1e-5, rtol=1e-5)
        spline = BSpline(np.r_[np.zeros(3), np.linspace(0, 1, 24), np.ones(3)], np.eye(26), 3)
        u = np.linspace(0, 1/23, 129)
        u = np.r_[u, 1-u]
        def max_end_curvature(cp):
            v = torch.as_tensor(spline(u, 1)).to(cp) @ cp
            a = torch.as_tensor(spline(u, 2)).to(cp) @ cp
            return ((v[..., 0]*a[..., 1] - v[..., 1]*a[..., 0]).abs() / v.norm(dim=-1)**3).max()
        self.assertGreater(max_end_curvature(before).item(), 1.6)
        self.assertLessEqual(max_end_curvature(after).item(), 1.60001)
        (trained - z).square().mean().backward()
        for p in (joint.main_pred[-1].weight, joint.terrain_decoder.geom.net[-1].weight,
                  joint.terrain_decoder.end.adjust[-1].weight):
            self.assertTrue(p.grad.isfinite().all() and p.grad.norm() > 0)

    def test_expert_interpolation(self):
        head = RouteLocationConditioner(16, 64)
        logits = torch.randn(2, 60, 48)
        controls = torch.zeros(2, 26, 2)
        controls[0, :, 1] = head.lateral[10]
        controls[1, :, 1] = (head.lateral[17] + head.lateral[18]) / 2
        logp = logits.log_softmax(1)
        expected = -(logp[0,10].mean() + .5*(logp[1,17]+logp[1,18]).mean())/2
        torch.testing.assert_close(head.expert_loss(logits, controls), expected)

    def test_shared_initialization_and_gradient_paths(self):
        args = dict(n_layers=1,n_heads=2,d_model=64,d_inner=128,map_channels=4,coordinate_scale=12.)
        torch.manual_seed(41)
        original = PathMeanFlowTransformer(**args).eval()
        torch.manual_seed(41)
        joint = PathMeanFlowTransformer(**args,location_conditioning=True).eval()
        for name, p in original.named_parameters():
            torch.testing.assert_close(joint.get_parameter(name),p,rtol=0,atol=0)
        image = torch.randn(2,4,120,120)
        noise = torch.randn(2,22,2)
        start = torch.tensor([[-.5,0.,1.,0.]]).repeat(2,1)
        goal = torch.tensor([[.5,0.,1.,0.]]).repeat(2,1)
        # DiT initializes its residual gates at zero. A trajectory update
        # opens them before trajectory gradients can reach the map branch.
        opt = torch.optim.AdamW(joint.parameters(), lr=1e-4)
        first = joint(image,noise,torch.ones(2),torch.zeros(2),start,goal)
        (first-noise).square().mean().backward()
        opt.step()
        state, features = joint(image,noise,torch.ones(2),torch.zeros(2),start,goal,return_features=True)
        self.assertEqual(tuple(features["location_logits"].shape),(2,60,48))
        classifier = joint.location_conditioner.classifier[-1].weight
        encoder = next(joint.map_fe_block1.parameters())
        grad, = torch.autograd.grad(state.square().mean(),classifier,retain_graph=True)
        self.assertGreater(grad.norm().item(),0.)
        controls = joint.decode_path_coordinates(noise,start,goal)
        ce = joint.location_conditioner.expert_loss(features["location_logits"],controls)
        gradients = torch.autograd.grad(ce,(classifier,encoder))
        self.assertTrue(all(g.isfinite().all() and g.norm() > 0 for g in gradients))


if __name__ == "__main__":
    unittest.main()
