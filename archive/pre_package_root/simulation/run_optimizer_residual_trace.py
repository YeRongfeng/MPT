"""Read-only optimizer instrumentation on the existing fixed 15-request replay."""
import argparse
from pathlib import Path
import signal

from simulation.run_overlap_fixed_requests import run
from simulation.run_scout_real_generation_pilot import handle_termination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, handle_termination)
    commands = Path(__file__).resolve().parent/'optimizer_residual_trace.gdb'
    run(args.output_dir.resolve(), 'after_overlap_fix',
        planner_prefix=f'gdb -q --batch -x {commands} --args')


if __name__ == '__main__':
    main()
