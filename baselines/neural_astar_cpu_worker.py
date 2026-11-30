"""Keep the official Neural A* timm runtime separate from Path MeanFlow's.

The two pinned timm versions cannot coexist in one interpreter. This worker
uses the existing planner unchanged and returns its measured CPU compute time.
"""

import argparse
import atexit
import json
from pathlib import Path
import subprocess
import sys


class NeuralAstarCPUWorker:
    def __init__(self, reference, log_file):
        self.log = Path(log_file).open('w')
        self.process = subprocess.Popen(
            [sys.executable, '-u', '-m', 'baselines.neural_astar_cpu_worker', '--reference', str(reference)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
        )
        atexit.register(self.close)
        self._receive()

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Neural A* worker exited; inspect its runtime log')
        return json.loads(line)

    def plan(self, task):
        self.process.stdin.write(json.dumps({'task_id': task.path_id}) + '\n')
        self.process.stdin.flush()
        return self._receive()

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=5)
        self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True)
    args = parser.parse_args()
    # Upstream progress output belongs in stderr, leaving stdout as JSON lines.
    import contextlib
    import time
    import numpy as np
    import torch
    from simulation.live_planning import build_live_task
    from baselines.neural_astar import load_neural_astar, plan_neural_astar

    reference = Path(args.reference)
    specs = json.loads((reference / 'manifest.json').read_text())['tasks']
    tasks = {s['task_id']: build_live_task(reference / 'frozen_grid.npz', start=np.asarray(s['start']),
                                         goal=np.asarray(s['goal']), task_id=s['task_id']) for s in specs}
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(sys.stderr):
        load_neural_astar(reference / 'frozen_neural_astar.pth', device='cpu')
        for _ in range(3):
            plan_neural_astar(tasks[specs[0]['task_id']], checkpoint=reference / 'frozen_neural_astar.pth', device='cpu')
    print(json.dumps({'ready': True}), flush=True)
    for line in sys.stdin:
        task = tasks[json.loads(line)['task_id']]
        with contextlib.redirect_stdout(sys.stderr):
            started = time.perf_counter()
            result = plan_neural_astar(task, checkpoint=reference / 'frozen_neural_astar.pth', device='cpu')
            elapsed = time.perf_counter() - started
        print(json.dumps({'found': bool(result['found']), 'path': result['path'].tolist() if result['found'] else None,
                          'frontend_compute_s': elapsed}), flush=True)


if __name__ == '__main__':
    main()
