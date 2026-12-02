"""Paired old/new Stage2 best checkpoints, crossed with both yaw rules."""
from simulation.evaluate_stage1_yaw_rules_20261106 import ROOT, evaluate_comparison


if __name__ == '__main__':
    evaluate_comparison({
        'old_best': ROOT / 'data/path_meanflow_forest_hab_15_9_9p1_20261101/stage2_best.pth',
        'new_best': ROOT / 'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106/stage2_best.pth',
    }, ROOT / 'simulation/diagnostics/stage2_best_cross_yaw_20261107', 'stage2_best.json')
