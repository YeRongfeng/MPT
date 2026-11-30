"""Generate one upstream method's paths for the frozen current CAP20 run."""
import argparse
from pathlib import Path

import torch

from simulation.preliminary_batch import METHODS, plan_manifest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'simulation/ros_ws/runtime/forest_stage2_cap20_20261028'
CHECKPOINT = ROOT / 'data/path_meanflow_forest_map_stage2_20261028/stage2_best.pth'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=METHODS)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.method == 'path_meanflow':
        from baselines.path_meanflow import load_path_meanflow
        load_path_meanflow(str(args.checkpoint), device='cuda')
    elif args.method == 'neural_astar':
        from baselines.neural_astar import load_neural_astar
        load_neural_astar(device='cuda')
    elif args.method == 'uneven_planner':
        import baselines.uneven as uneven
        uneven.RUNTIME = args.run_dir / 'planner_runtime/uneven'
    plan_manifest(args.run_dir / 'manifest.json', method=args.method, output_dir=args.run_dir / 'plans',
                  checkpoint=args.checkpoint, source_seed=20260831,
                  device='cuda' if args.method in ('path_meanflow', 'neural_astar') else 'cpu',
                  resume=True)


if __name__ == '__main__':
    main()
