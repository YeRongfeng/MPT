"""Check the sign of archived Gazebo normals and replay saved spline geometry on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.ndimage import binary_erosion

from path_meanflow.geometry.boundary_path import FirstOrderBoundaryConstrainedBSpline
from path_meanflow.geometry.bspline import create_bspline_basis_matrix
from path_meanflow.geometry.canonical import canonicalize_pose, decanonicalize_trajectory
from path_meanflow.config import CANONICAL_MAP_CONFIG, MAP_CONFIG


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "baselines/evaluation_results/matched_se2_20261124_r2"
GRID = ROOT / "simulation/ros_ws/runtime/forest_hab_teb100_repeat3_20261103/frozen_grid.npz"


def check_grid_normal_sign():
    with np.load(GRID) as grid:
        z = grid["elevation"].astype(np.float64)
        x, y = grid["x"], grid["y"]
        nx, ny, nz = (grid[k] for k in ("normal_x", "normal_y", "normal_z"))
        free = grid["obstacle_mask"] <= 0.5
    dz_dy, dz_dx = np.gradient(z, y, x)
    # On z=f(x,y) an upward plane normal satisfies grad(z)=(-nx/nz,-ny/nz).
    slope_x = -nx / np.where(nz > 1e-3, nz, np.nan)
    slope_y = -ny / np.where(nz > 1e-3, nz, np.nan)
    from_height = np.hypot(dz_dx, dz_dy)
    from_normal = np.hypot(slope_x, slope_y)
    stencil_ok = binary_erosion(free & np.isfinite(z + dz_dx + dz_dy + slope_x + slope_y))
    xx, yy = np.meshgrid(x, y)
    slope_floor = np.tan(np.deg2rad(5))
    selected = (stencil_ok & (np.maximum(abs(xx), abs(yy)) < MAP_CONFIG.half_extent)
                & (from_height >= slope_floor) & (from_normal >= slope_floor))
    cosine = ((dz_dx[selected] * slope_x[selected] + dz_dy[selected] * slope_y[selected])
              / (from_normal[selected] * from_height[selected]))
    return {
        "source": str(GRID.relative_to(ROOT)),
        "selection": "central 20 m; valid non-obstacle stencil; both slope estimates >= 5 degrees",
        "cells": int(cosine.size),
        "dot_positive": int((cosine > 0).sum()),
        "median_cosine": float(np.median(cosine)),
        "cosine_p10_p90": np.percentile(cosine, [10, 90]).tolist(),
    }


def check_native_capture(output):
    # Replay recorded states with known physical curves, without sampling a network.
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    tasks = {r["task_id"]: r for r in manifest["tasks"]}
    metrics = json.loads((ARCHIVE / "pmf_corrected.json").read_text())["records"]
    stored_peak = {r["path_id"]: r["max_curvature"] for r in metrics}
    rep = FirstOrderBoundaryConstrainedBSpline()
    scale = CANONICAL_MAP_CONFIG.half_extent
    _, knots = create_bspline_basis_matrix(rep.dense_points, rep.num_control_points, rep.degree)
    u = np.linspace(0, 1, rep.demonstration_fit_curvature_audit_points)
    rows = []
    for task_id in (0, 1, 2):
        task = tasks[task_id]
        start, goal = [torch.tensor(task[k], dtype=torch.float64) for k in ("start", "goal")]
        with np.load(ARCHIVE / "paths" / f"pmf_{task_id:03d}.npz") as archive:
            state = torch.from_numpy(archive["corrected_state"]).double()
            archived_path = archive["corrected_path"]
        # Same normalization and change of frame as the yaw-v5 model decoder.
        s = canonicalize_pose(start, start, goal)
        g = canonicalize_pose(goal, start, goal)
        s[:2] /= scale
        g[:2] /= scale
        ctrl_task = rep.decode_control_points(state, s, g)[0] * scale
        ctrl = decanonicalize_trajectory(ctrl_task, start, goal).numpy()
        spline = BSpline(knots, ctrl, rep.degree)
        pos = spline(np.linspace(0, 1, len(archived_path)))
        d1, d2 = spline.derivative(1)(u), spline.derivative(2)(u)
        kappa = abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1)**3
        pos_error = float(np.linalg.norm(pos - archived_path[:, :2], axis=1).max())
        peak_error = abs(float(kappa.max()) - stored_peak[task_id])
        rows.append(dict(task_id=task_id, position_max_error_m=pos_error,
                         abs_curvature_peak_per_m=float(kappa.max()), peak_error_per_m=peak_error))
        if task_id == 0:
            np.savez_compressed(output / "native_curve_example.npz", free_state=state.numpy(),
                                start=start.numpy(), goal=goal.numpy(), knots=knots, degree=rep.degree,
                                world_controls=ctrl, audit_u=u, absolute_curvature=kappa,
                                source="archived corrected_state, no new planner call")
    return {"source": str(ARCHIVE.relative_to(ROOT)), "archive_field": "corrected_state",
            "construction": "stored 44-D state and physical poses to 26 world controls; no refit",
            "rows": rows, "passed": all(r["position_max_error_m"] < 2e-5
                                        and r["peak_error_per_m"] < 2e-4 for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    result = {"legacy_grid": check_grid_normal_sign(),
              "spline_export": check_native_capture(args.output)}
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    if not result["spline_export"]["passed"]:
        raise SystemExit("Saved spline geometry did not reproduce the archived audit")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
