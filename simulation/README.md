# Preliminary Gazebo simulation bridge

This overlay reuses the legacy `/home/sdu/yrf` Gazebo world, Scout model,
`move_base`, and TEB local planner without modifying that workspace. The global
planner is replaced by `mpt_simulation_bridge/ExternalPathGlobalPlanner`, which
accepts an upstream `nav_msgs/Path` on `/mpt/global_path`.

Outputs from this workflow are diagnostics until the shared task manifest,
timeouts, denominators, and method/resource settings are frozen.

The bridge currently accepts paths from these upstream methods:

- Boundary-Constrained Path MeanFlow
- Uneven Planner
- T-Hybrid A*
- Neural A*

`simulation.preliminary_batch` provides three explicit stages:

1. `manifest` samples deterministic paired tasks from the largest connected
   valid region of the captured 20 m map crop. Start yaw follows the endpoint
   chord, while goal yaw is sampled independently and requires a valid terminal
   approach corridor.
2. `plan` generates all paths for one method in one process so model, map, and
   ROS planner caches can be reused.
3. `summarize` keeps planning-found, all-task closed-loop success, and
   conditional closed-loop success denominators separate. Uneven Planner map
   setup time is reported separately from its A* plus optimization time.

The ROS-side `run_preliminary_batch.py` executes successful paths in paired
task order. It restarts `move_base` and resets the Scout model before every
run, resumes existing outputs on request, and aborts after three consecutive
infrastructure failures. A run succeeds only when `move_base` succeeds and the
final position and wrapped yaw errors are both at most 0.35. Runtime artifacts belong under
`simulation/ros_ws/runtime/` and remain diagnostic rather than paper evidence.


## Frozen Gazebo smoke

The upstream TEB profiles are `loose`, `standard`, and `strict`. The Gazebo smoke
uses the captured robot and controller parameters under
`simulation/benchmarks/gazebo_smoke/inputs`. Build the preload library when
setting up that benchmark on a new machine.

```bash
gcc -shared -fPIC simulation/benchmarks/gazebo_smoke/inputs/teb/no_gazebo_core.c \
  -o simulation/benchmarks/gazebo_smoke/inputs/teb/no_gazebo_core.so
```

See the [smoke report](benchmarks/gazebo_smoke/REPORT.md) for the recorded runs.
