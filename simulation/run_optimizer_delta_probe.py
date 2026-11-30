"""One-variable CPU probe: tighten inner cost-change stop, leave production YAML alone."""
import argparse
from pathlib import Path
import signal

import yaml

import simulation.run_overlap_fixed_requests as replay
from simulation.run_scout_real_generation_pilot import handle_termination, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    original_execute = replay.execute

    def execute_probe(output, scope, jobs):
        profile = output/'planner_params.yaml'
        original = yaml.safe_load(profile.read_text())
        assert original['alm_traj_opt']['delta'] == 1e-4
        candidate = yaml.safe_load(profile.read_text())
        candidate['alm_traj_opt']['delta'] = 1e-6
        profile.write_text(yaml.safe_dump(candidate, sort_keys=False))
        scope.update(evidence_label='fixed_15_train_requests_single_inner_delta_probe',
                     diagnostic_change={'alm_traj_opt/delta': {'before':1e-4, 'candidate':1e-6}},
                     basis='All 135 inner solves stopped on past/delta; 1e-6 is the vendored LBFGS default.',
                     production_parameters_changed=False)
        save(output/'plan.json', {'scope':scope, 'jobs':jobs})
        original_execute(output, scope, jobs)

    replay.execute = execute_probe
    signal.signal(signal.SIGTERM, handle_termination)
    replay.run(args.output_dir.resolve(), 'after_overlap_fix')


if __name__ == '__main__':
    main()
