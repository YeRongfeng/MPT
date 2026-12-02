"""Check actual-model JVP using reverse-mode duality and FD step convergence."""
import argparse
import json
from pathlib import Path

import torch
from torch.func import functional_call, jvp

from simulation.run_forest_stage1_overfit import load_fixed_batch
import posterior_pipeline as p


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    batch, _ = load_fixed_batch()
    results = {}
    for name, file in dict(constrained_stage1=ROOT/'data/path_meanflow_forest_constrained_20261022/stage1_best.pth',
        overfit_eight=ROOT/'simulation/diagnostics/forest_stage1_overfit_20261023/eight_targets_final.pth').items():
        saved = torch.load(file, map_location='cpu', weights_only=False)
        model = p.PathMeanFlowTransformer(**saved['model_args']).to('cuda')
        model.load_state_dict(saved['model_state_dict'], strict=True)
        model.eval()
        del saved
        params, buffers = dict(model.named_parameters()), dict(model.named_buffers())
        start, goal = p.normalize_poses(batch['start_pose'], batch['goal_pose'], model.coordinate_scale, 'cuda')
        target = batch['path_coordinates']
        gen = torch.Generator(device='cuda').manual_seed(20361023)
        source = torch.randn(target.shape, device='cuda', generator=gen)
        t1, t2 = model.sample_timesteps(8, 'cuda', gen), model.sample_timesteps(8, 'cuda', gen)
        t, r = torch.maximum(t1, t2), torch.minimum(t1, t2)
        endpoint = torch.rand(8, device='cuda', generator=gen)<.25
        t, r = torch.where(endpoint, 1., t), torch.where(endpoint, 0., r)
        z = (1-t[:, None, None])*target+t[:, None, None]*source
        v = source-target
        def fn(z, t, r):
            x = functional_call(model, {**params, **buffers}, (batch['map'], z, t, r, start, goal))
            return (z-x)/(t[:, None, None]+1e-5)
        with torch.enable_grad(), torch.backends.cuda.sdp_kernel(enable_flash=False,
                enable_mem_efficient=False, enable_math=True):
            primal, tangent = jvp(fn, (z, t, r), (v, torch.ones_like(t), torch.zeros_like(r)))
            primal, tangent = primal.detach(), tangent.detach()
            regular = fn(z, t, r).detach()
            steps = []
            for step in (.01, .003, .001, .0003, .0001, .00003):
                if step >= float((t-r).min()):
                    continue
                fd = ((fn(z+step*v, t+step, r)-fn(z-step*v, t-step, r))/(2*step)).detach()
                # At t=1,r=0 the model clamps h=t-r at its upper boundary.
                # Central FD crosses that kink; use the in-domain left derivative.
                left = ((3*regular-4*fn(z-step*v, t-step, r)+fn(z-2*step*v, t-2*step, r))/(2*step)).detach()
                domain_fd = torch.where(endpoint[:, None, None], left, fd)
                steps.append(dict(step=step, central_relative_rms=float(torch.sqrt((fd-tangent).square().mean())/
                    torch.sqrt(tangent.square().mean())), max_abs=float((fd-tangent).abs().max())))
                steps[-1]['domain_aware_relative_rms'] = float(torch.sqrt((domain_fd-tangent).square().mean())/
                                                              torch.sqrt(tangent.square().mean()))
            zz, tt = z.detach().requires_grad_(True), t.detach().requires_grad_(True)
            reverse_output = fn(zz, tt, r)
            projections = []
            for i in range(4):
                w = torch.randn(z.shape, device='cuda', generator=gen)
                gz, gt = torch.autograd.grad((reverse_output*w).sum(), (zz, tt), retain_graph=i<3)
                reverse_dot = (gz*v).sum()+gt.sum()
                forward_dot = (tangent*w).sum()
                projections.append(dict(forward_dot=float(forward_dot), reverse_dot=float(reverse_dot),
                    relative_error=float((reverse_dot-forward_dot).abs()/torch.maximum(reverse_dot.abs(), forward_dot.abs()).clamp_min(1e-8))))
        results[name] = dict(primal_max_difference=float((primal-regular).abs().max()),
                             fd=steps, reverse_mode_projections=projections)
        print(json.dumps(dict(name=name, **results[name])), flush=True)
        del model, params, buffers, reverse_output
        torch.cuda.empty_cache()
    (args.output_dir/'crosscheck.json').write_text(json.dumps(dict(optimizer_updates=0, results=results), indent=2)+'\n')


if __name__ == '__main__':
    main()
