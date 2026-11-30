"""Hold fixed a level terrain and the random draw, and independently open or block corridors."""

import argparse
import json
import tempfile
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline

from baselines.check_route_choice_maps import START, GOAL, curve_x, witness
from baselines.check_route_choice_normals import CHECKPOINTS, SEED, training_input
from baselines.forward_path_metrics import audit_native_samples
from baselines.run_route_choice_pair import (
    FIXTURE, LIMITS, ROOT, SPACINGS, abs_curvature, capture_prepared_maps,
    classify_crossings, write_csv,
)
from deployment.maps import TerrainMap
from map_config import MAP_CONFIG
from path_inputs import MASK_NOISE_SEED_OFFSET, erode_mask_for_vehicle

CASES = ("open", "upper", "lower")
SIDES = {"center": 0, "upper": 1, "lower": -1}


def create_fixture(out):
    with np.load(FIXTURE / "map_flat.npz") as saved:
        base = dict(saved)
    xx, yy = np.meshgrid(base["x"], base["y"])
    pillar = np.abs(xx) <= 3.
    tiles = {}
    opening_bounds = {}
    for name in CASES:
        obstacle = base["obstacle_mask"].copy()
        if name == "open":
            obstacle[pillar & (np.abs(yy) < 3.4)] = 0
        else:
            obstacle[pillar & (yy * SIDES[name] < 0)] = 1
        mask = erode_mask_for_vehicle(1 - obstacle)
        middle_columns = np.abs(base["x"]) < .11
        assert np.array_equal(mask[:, middle_columns][:, 0], mask[:, middle_columns][:, 1])
        ys = base["y"][mask[:, middle_columns][:, 0] > .5]
        assert len(ys) and np.allclose(np.diff(ys), MAP_CONFIG.resolution)
        opening_bounds[name] = [float(ys[0] - .5 * MAP_CONFIG.resolution),
                                float(ys[-1] + .5 * MAP_CONFIG.resolution)]
        if name != "open":
            assert np.all(ys * SIDES[name] > 0)
        fname = out / f"map_{name}.npz"
        np.savez_compressed(fname, **dict(base, obstacle_mask=obstacle, vehicle_center_mask=mask))
        tiles[name] = TerrainMap.from_npz(fname)
    design = dict(stage_weights={s: str(p.relative_to(ROOT)) for s, p in CHECKPOINTS.items()},
                  start=START, goal=GOAL, seed=SEED, noise_seed=SEED + MASK_NOISE_SEED_OFFSET,
                  map_source=str((FIXTURE / "map_flat.npz").relative_to(ROOT)),
                  open="Clear interior |x|<=3 m, |y|<3.4 m. Preserve original rooms and perimeter.",
                  upper="Close the lower passage within |x|<=3; preserve the upper passage and both rooms.",
                  lower="Close the upper passage within |x|<=3; preserve the lower passage and both rooms.",
                  primary="Every native one-step curve must pass all hard checks in its own map. Both forced corridors must pass for one paired switch.",
                  input_contract="At cells with unchanged mask the complete tensor must remain unchanged. Switched cells change mask and the corresponding normal/hidden noise.",
                  classification="Relative to the open vehicle-center band at x=0; record every crossing and direction.",
                  witness_expected={case:{branch: case == "open" or case == branch for branch in SIDES} for case in CASES},
                  allowed_band_y_m_at_x_0=opening_bounds, curvature_limits=LIMITS, max_arc_steps_m=SPACINGS,
                  forwards_per_model=3, device="cpu", solver="pmf_onestep", layout_count=1)
    (out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    return tiles, design


def verify_references(tiles, design, out):
    rows = []
    native_x = np.linspace(-8., 8., 16001)
    for branch, side in SIDES.items():
        _, native_yaw, kappa = curve_x(native_x, side)
        native_arc = cumulative_trapezoid(1 / np.cos(native_yaw), native_x, initial=0.)
        for step in SPACINGS:
            xy, yaw, curvature = witness(side, step)
            arc = np.interp(xy[:, 0], native_x, native_arc)
            first = np.column_stack((np.cos(yaw), np.sin(yaw)))
            second = curvature[:, None] * np.column_stack((-np.sin(yaw), np.cos(yaw)))
            for name, tile in tiles.items():
                for limit in LIMITS:
                    row = audit_native_samples(xy, first, second, yaw, arc, START, GOAL,
                                               tile.layers["yaw_v5_esdf"], tile.layers["vehicle_center_mask"],
                                               limit, dense_abs_curvature=kappa)
                    assert row["joint_ok"] == design["witness_expected"][name][branch], (name, branch, row)
                    assert row["forbidden_ok"] == row["joint_ok"] and all(v for k,v in row.items()
                           if k.endswith("_ok") and k not in ("forbidden_ok","joint_ok"))
                    rows.append(dict(map=name, witness=branch, step_m=step, kappa_limit_m_inv=limit, **row))
    write_csv(out / "witnesses.csv", rows)


def input_check(files):
    maps = {}
    fixed = {}
    calls = 0
    max_error = 0.
    for raw in files:
        stage, name = raw.stem.split("_")
        with np.load(raw) as a:
            maps[stage, name] = a["model_input"]
            calls += int(a["observed_forward_calls"])
            max_error = max(max_error, float(a["training_input_max_error"]))
            for key in ("source_noise", "start_condition", "goal_condition"):
                if key not in fixed:
                    fixed[key] = a[key]
                assert np.array_equal(fixed[key], a[key]), key
    assert calls == len(files) == 6
    for name in CASES:
        assert np.array_equal(maps["stage1", name], maps["stage2", name])
    paired_cells = {}
    for a,b in combinations(CASES, 2):
        left, right = maps["stage1", a], maps["stage1", b]
        changed = left[3] != right[3]
        assert changed.any() and np.array_equal(left[:, ~changed], right[:, ~changed])
        paired_cells[a + "_" + b] = int(changed.sum())
    return dict(observed_forwards=calls, max_training_tensor_error=max_error,
                equal_source_noise_and_endpoints=True, stages_tensor_match=True,
                all_common_free_and_hidden_cells_match=True, changed_canonical_mask_cells=paired_cells)


def score_model(stage, name, datafile, tile, band):
    with np.load(datafile) as a:
        spline = BSpline(a["knots"], a["world_controls"].astype(float), int(a["degree"]))
        path = a["native_output"]
    error = float(np.linalg.norm(spline(np.linspace(0., 1., len(path))) - path[:, :2], axis=1).max())
    assert error < 2e-5
    knots = np.unique(np.r_[spline.t, np.linspace(0, 1, 16001)])
    first, second = spline.derivative(1), spline.derivative(2)
    curvature = abs_curvature(first(knots), second(knots))
    cumulative_arc = cumulative_trapezoid(np.linalg.norm(first(knots), axis=1), knots, initial=0.)
    crossings = classify_crossings(spline, {name:band})
    rows, seen = [], {}
    for step in SPACINGS:
        arc_grid = np.linspace(0, cumulative_arc[-1], 1 + int(np.ceil(cumulative_arc[-1] / step)))
        u = np.unique(np.r_[np.interp(arc_grid, cumulative_arc, knots), spline.t])
        arc = np.interp(u, knots, cumulative_arc)
        assert np.diff(arc).max() <= step + 1e-8
        xy, d = spline(u), first(u)
        yaw = np.arctan2(d[:, 1], d[:, 0])
        for limit in LIMITS:
            metrics = audit_native_samples(xy, d, second(u), yaw, arc, START, GOAL,
                      tile.layers["yaw_v5_esdf"], tile.layers["vehicle_center_mask"], limit,
                      dense_abs_curvature=curvature)
            gates = {k:v for k,v in metrics.items() if k.endswith("_ok")}
            if limit in seen:
                assert seen[limit] == gates
            seen[limit] = gates
            rows.append(dict(stage=stage, map=name, step_m=step, kappa_limit_m_inv=limit,
                             generated=True, x0_crossing_y_values=json.dumps([e["y_m"] for e in crossings]),
                             x0_crossing_region=",".join(e["region"] for e in crossings),
                             eastward_crossings=json.dumps([e["eastward"] for e in crossings]),
                             min_y_m_at_x0=band[0], max_y_m_at_x0=band[1], arc_length_m=float(arc[-1]),
                             native_replay_max_error_m=error,
                             failed_gates=" ".join(k for k,v in gates.items() if not v and k!="joint_ok"),
                             **metrics))
    return rows, spline(np.linspace(0, 1, 2001))


def plot(out, tiles, curves):
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.3), sharex=True, sharey=True)
    refs = {"open":witness(0, .025)[0], "upper":witness(1, .025)[0], "lower":witness(-1, .025)[0]}
    for i, stage in enumerate(CHECKPOINTS):
        for j, name in enumerate(CASES):
            ax = axes[i,j]
            ax.imshow(tiles[name].layers["vehicle_center_mask"], extent=(-10,10,-10,10), origin="lower",
                      cmap=ListedColormap(["#626e78","#e6efe7"]), interpolation="nearest", vmin=0, vmax=1)
            ax.plot(*refs[name].T, ls="--", color="#3a413f", lw=1.7, label="Verified reference")
            ax.plot(*curves[stage, name].T, color="#0763a0", lw=2.4, label="Model output")
            ax.scatter([-8,8],[0,0], c="white", edgecolors="#142d40", s=20, zorder=3)
            ax.axvline(0, color="#4d5261", lw=.7, ls=":")
            ax.set(aspect="equal", xlim=(-9.5,9.5), ylim=(-4.2,4.2))
            if not i:
                ax.set_title({"open":"Open interior", "upper":"Upper passage only","lower":"Lower passage only"}[name])
            if j==0:
                ax.set_ylabel(f"Stage {i+1}\nWorld y (m)")
            if i==1:
                ax.set_xlabel("World x (m)")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0,.08,1,1))
    fig.savefig(out/"paths.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "paths").mkdir()
    torch.set_num_threads(1)
    tiles, design = create_fixture(out)
    verify_references(tiles, design, out)
    start, goal = np.float32(START), np.float32(GOAL)
    oracle = {}
    for name, tile in tiles.items():
        xy, yaw, _ = witness(SIDES.get(name, 0), .025)
        with tempfile.TemporaryDirectory() as tmp:
            oracle[name] = training_input(Path(tmp), tile.layers, start, goal, demonstration=np.column_stack([xy, yaw]))
    print("Design, maps and reference scores frozen. Starting six one-step CPU draws.", flush=True)
    files = capture_prepared_maps(out, start, goal, tiles, oracle)
    checks = input_check(files)
    rows, curves = [], {}
    for p in files:
        stage, name = p.stem.split("_")
        res, curves[stage,name] = score_model(stage, name, p, tiles[name], design["allowed_band_y_m_at_x_0"][name])
        rows.extend(res)
    write_csv(out / "results.csv", rows)
    displacements = {}
    for stage in CHECKPOINTS:
        displacements[stage] = {a + "_" + b:float(np.max(np.linalg.norm(curves[stage,a]-curves[stage,b],axis=1)))
                                 for a,b in combinations(CASES,2)}
    plot(out, tiles, curves)
    manifest = dict(kind="single_layout_single_seed_flat_obstacle_diagnostic", design_file="design.json",
                    input_checks=checks, all_gates_agree_across_arc_steps=True,
                    max_same_parameter_displacements_m_2001_points=displacements,
                    observed_joint_at_1p6={r["stage"]+"_"+r["map"]:r["joint_ok"] for r in rows
                                           if r["step_m"] == .025 and r["kappa_limit_m_inv"] == 1.6})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
