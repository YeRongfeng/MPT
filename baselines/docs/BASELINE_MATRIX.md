# Baseline comparison matrix

2026-11-24 口径修正：下文保留历史实现清单。原版 Neural A* 是 XY 路线搜索，不能把其部分约束通过率直接用于完整 SE(2) 任务排名。已完成的[共用车辆后端对照](../evaluation_results/matched_se2_20261124_r2/REPORT.md)及[执行协议](FAIR_SE2_COMPARISON_20261124.md)给两个前端相同的实际起终切向、曲率、地形约束与修正预算；必须明确标为适配流程，不能当作原生 Neural A* 或原生 PMF 的结果。

This is the working inventory before reproducing the next baselines. All
implementations and artifacts belong under `baselines/`; external workspaces
are read-only references.

## Core comparison set

These are the methods currently intended for the main comparison, subject to
successful source recovery and a fair adapter.

| Method | Family | Deployment information | Online computation | Output contract | Current status | Planned order |
|---|---|---|---|---|---|---:|
| Uneven Planner | Search + trajectory optimization | Report full observation and partial point-cloud observation as separate input configurations | Kino A* initialization plus ALM trajectory optimization | SE(2) trajectory, converted to XY for the shared checker | The earlier 800-task full-observation result is invalid because an empty map cache bypassed PCD terrain construction. Corrected partial-observation validation is running | 1 |
| Neural A* | Learned search/planning | Official ICML-2021 implementation, Moore mechanism; physical map frame and frozen UAV mask protocol | Test-time learned search, not a single plain forward pass | Path output converted to the shared XY/SE(2) contract | 20-epoch training and frozen 60-environment/800-task validation evaluation are complete; Found=100% and Feasible@1=0%, with curvature/yaw as the dominant failures | 2 |
| Kicki neural B-spline | Neural vehicle-path generation | Official `bspline` branch, commit `fc61a01` | Neural inference with analytic endpoint/B-spline structure | B-spline/SE(2) path converted to the shared checker | Source is vendored; its 256x128 map input, vehicle-frame scaling, and pretrained model bundle still need an MPT adapter | 3 |
| MPD | Multi-step generative planning | Official `mpd-splines-public`, commit `3676cbf` | Multi-step generation plus deployment-time guidance | B-spline path output converted to the shared XY contract | Source is vendored; official interface is IsaacGym/robot-specific and model directories are external, so the MPT adapter is still pending | 4 |

The four methods above must be compared using their native computation pattern.
The shared evaluator standardizes validity metrics, but it must not turn a
search or guided multi-step method into an artificial one-forward baseline.

## Path MeanFlow rows

| Method | Configuration | Deployment information | Status | Table treatment |
|---|---|---|---|---|
| Boundary-Constrained Path MeanFlow | Pretraining checkpoint | Partial observation, mask, start/goal, source | Current canonical pretraining completed, but its standalone shared 800-task row is not yet recorded. The older physical-frame checkpoint has Feasible@1=27.5% and is not the direct predecessor of the current PMTA checkpoint | Current ablation row pending; keep the older result as a labeled reference only |
| Boundary-Constrained Path MeanFlow | PMTA checkpoint | Same deployment inputs as the pretraining checkpoint; complete terrain is training/validation only | The endpoint-trained checkpoint completed 50,000 updates and frozen 60-environment/800-task validation; Feasible@1=54.375%. Random-interval PMTA remains shelved diagnostic work | Main method candidate; retain the validation evidence label and do not present it as final-test evidence |

## Existing optional or diagnostic rows

| Method | Why it is separate | Current status | Treatment |
|---|---|---|---|
| T-Hybrid A* | Terrain-aware search baseline with an official ROS node; already has a smoke adapter | ROS smoke exists, full evaluation not done | Supplementary or an additional search row after the protocol is frozen |

## Shared evaluation boundary

All executable rows should eventually produce a path plus method-native timing
and iteration/NFE metadata. The shared hard checker reports planning support,
stability, curvature, endpoint yaw, finite values, and path length. Timeout,
no-path, numerical failure, and malformed output count as infeasible.

Full terrain is allowed for the privileged Uneven Planner configuration and for offline
hard checking. Partial-information rows must receive the frozen observation and
mask protocol; privileged terrain must not be passed into their deployment
adapter.

Neural A* has completed frozen validation. Uneven Planner partial-observation
validation is running after invalidating the earlier full-observation adapter.
The remaining core implementation order is Kicki and then MPD. T-Hybrid remains
an optional search row whose full evaluation still requires a frozen protocol
and approved evaluation budget.
