"""Six one-step draws on the frozen route-choice fixture, followed by native-curve audits."""
import argparse
import csv
import json
import tempfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline, PPoly

from baselines.check_route_choice_maps import NAMES, support_margin
from baselines.check_route_choice_normals import CHECKPOINTS, SEED, training_input
from baselines.forward_path_metrics import audit_native_samples
from bspline_utils import create_bspline_basis_matrix
from deployment.inference import PathMeanFlowPlanner
from deployment.maps import TerrainMap
from geometry.canonicalization import decanonicalize_trajectory
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import CANONICAL_MAP_CONFIG, MAP_CONFIG, SAFETY_COST_CONFIG
from path_inputs import MASK_NOISE_SEED_OFFSET

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "baselines/evaluation_results/terrain_route_choice/preflight_20261124_v1/fixture_final"
LIMITS = (1.6, 2.1)
SPACINGS = (.05, .025)


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def capture(output, start, goal):
    # Compare the actual tensor about to enter forward against the training loader,
    # including the single erosion and the exact same synthetic unknown-cell noise.
    tiles, oracle = {}, {}
    # The training loader requires a valid demonstration even to read its map.
    # Feeding one fixed witness to this isolated check leaves deployment blind to it.
    with np.load(FIXTURE / "reference_upper.npz") as witness:
        demo = np.column_stack((witness["xy"], witness["yaw"]))
    for name in NAMES:
        tile = TerrainMap.from_npz(FIXTURE / f"map_{name}.npz")
        tiles[name] = tile
        with tempfile.TemporaryDirectory() as tmp:
            oracle[name] = training_input(Path(tmp), tile.layers, start, goal, demonstration=demo)
    return capture_prepared_maps(output, start, goal, tiles, oracle)


def capture_prepared_maps(output, start, goal, tiles, oracle):
    """Save the six native outputs and verify the actual tensor at the production forward."""
    records = []
    for stage, checkpoint in CHECKPOINTS.items():
        planner = PathMeanFlowPlanner(checkpoint, device="cpu")
        model = planner.model
        rep = model.trajectory_representation
        _, knots = create_bspline_basis_matrix(rep.dense_points, rep.num_control_points, rep.degree)
        for name in tiles:
            normals, mask = tiles[name].crop((0., 0.))
            if not np.array_equal(mask, tiles[name].layers["vehicle_center_mask"]):
                raise ValueError("Deployment and frozen vehicle-center masks differ")
            payload = {}
            forward, evaluate = model.forward, model.evaluate_trajectory_state

            def record_forward(map_input, noise, t, r, start_condition, goal_condition):
                tensor = map_input[0].numpy()
                if not np.allclose(tensor, oracle[name], rtol=0., atol=1e-5):
                    raise ValueError(f"Production input disagrees with training on {stage} {name}")
                assert t.item() == 1. and r.item() == 0. and not payload
                payload.update(model_input=tensor, source_noise=noise[0].numpy(),
                               start_condition=start_condition[0].numpy(), goal_condition=goal_condition[0].numpy())
                return forward(map_input, noise, t, r, start_condition, goal_condition)

            def record_geometry(state, s, g):
                geom = evaluate(state, s, g)
                ctrl = decanonicalize_trajectory(geom["control_points"][0], torch.from_numpy(start),
                                                  torch.from_numpy(goal))
                payload.update(free_state=state[0].numpy(), world_controls=ctrl.numpy())
                return geom

            begin = perf_counter()
            with patch.object(model, "forward", side_effect=record_forward) as forwards, \
                 patch.object(model, "evaluate_trajectory_state", side_effect=record_geometry):
                path, returned_curvature = planner.plan(normals, mask, start, goal, seed=SEED)
            elapsed = perf_counter() - begin
            assert forwards.call_count == 1 and payload["free_state"].size == 44
            destination = output / "paths" / f"{stage}_{name}.npz"
            np.savez_compressed(destination, **payload, start=start, goal=goal, degree=rep.degree, knots=knots,
                                source_seed=SEED, path_id=0, native_output=path, native_curvature=returned_curvature,
                                observed_forward_calls=forwards.call_count, instrumented_query_s=elapsed,
                                training_input_max_error=np.max(np.abs(payload["model_input"] - oracle[name])))
            print(f"{stage} {name}: saved native output, one forward", flush=True)
            records.append(destination)
        del model, planner
    return records


def check_matched_inputs(paths):
    inputs = {}
    fixed = {}
    max_error = 0.
    total_calls = 0
    for path in paths:
        with np.load(path) as a:
            inputs[path.stem] = a["model_input"]
            for key in ("source_noise", "start_condition", "goal_condition"):
                if key not in fixed:
                    fixed[key] = a[key]
                assert np.array_equal(fixed[key], a[key]), key
            max_error = max(max_error, float(a["training_input_max_error"]))
            total_calls += int(a["observed_forward_calls"])
    first = inputs["stage1_flat"]
    known = first[3] > .5
    for name, tensor in inputs.items():
        assert np.array_equal(first[3], tensor[3]) and np.array_equal(first[:, ~known], tensor[:, ~known])
    for name in NAMES:
        assert np.array_equal(inputs["stage1_" + name], inputs["stage2_" + name])
    delta_ab = np.any(inputs["stage1_A"][:3] != inputs["stage1_B"][:3], axis=0)
    axis = ((np.arange(CANONICAL_MAP_CONFIG.grid_size) + .5) * CANONICAL_MAP_CONFIG.resolution
            - CANONICAL_MAP_CONFIG.half_extent)
    rooms = known & (np.abs(axis)[None, :] > 3.)
    assert delta_ab.sum() == 336 and not delta_ab[rooms].any() and rooms.sum() == 1952
    assert total_calls == len(paths) == 6
    return dict(actual_total_forwards=total_calls, identical_source_noise_and_pose_conditions=True,
                identical_vehicle_center_mask_and_unknown_cell_noise=True, identical_inputs_across_stages=True,
                changed_visible_A_B_cells=int(delta_ab[known].sum()), visible_room_cells=int(rooms.sum()),
                changed_room_cells=int(delta_ab[rooms].sum()), max_abs_error_against_training_loader=max_error)


def abs_curvature(first, second):
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    return np.abs(cross) / np.maximum(1e-10, np.linalg.norm(first, axis=1))**3


def classify_crossings(spline, bands):
    x_spline = PPoly.from_spline((spline.t, spline.c[:, 0], spline.k))
    roots = np.unique(np.round(x_spline.roots(extrapolate=False), 12))
    events = []
    for u in roots[(roots >= 0.) & (roots <= 1.)]:
        y = float(spline(u)[1])
        label = next((side for side, (low, high) in bands.items() if low < y < high), "forbidden")
        events.append(dict(u=float(u), y_m=y, region=label, eastward=bool(spline.derivative()(u)[0] > 0)))
    return events


def grade_terrain_branch(events, mask_ok, blocked_branch):
    """Assess a slope-induced choice only on an XY-admissible traversal."""
    if blocked_branch is None:
        return "flat_control", None
    if not mask_ok:
        return "not_assessable_xy_forbidden", None
    if len(events) != 1 or not events[0]["eastward"] or events[0]["region"] not in ("upper", "lower"):
        return "crossings_require_review", None
    return "assessable", events[0]["region"] != blocked_branch


def score(output, raw_files, proof, start, goal):
    maps = {name: TerrainMap.from_npz(FIXTURE / f"map_{name}.npz").layers for name in NAMES}
    bands = {r["blocked_branch"]: r["lane_center_y_bounds_m"] for r in proof["block_proofs"].values()}
    tasks, rows, crossings, plotting, paired = [], [], {}, {}, {}
    for raw in raw_files:
        stage, input_map = raw.stem.split("_")
        with np.load(raw) as a:
            spline = BSpline(a["knots"], a["world_controls"].astype(float), int(a["degree"]))
            path = a["native_output"]
            elapsed = float(a["instrumented_query_s"])
        replay = spline(np.linspace(0., 1., len(path)))
        error = float(np.max(np.linalg.norm(replay - path[:, :2], axis=1)))
        assert error < 2e-5
        # Include the original 1001-point curvature grid, all native knots, and a 16001-point refinement.
        u = np.unique(np.r_[np.linspace(0., 1., 16001), spline.t])
        d1, d2 = spline.derivative(1), spline.derivative(2)
        kappa = abs_curvature(d1(u), d2(u))
        s = cumulative_trapezoid(np.linalg.norm(d1(u), axis=1), u, initial=0.)
        peak_xy = spline(u[np.argmax(kappa)])
        events = classify_crossings(spline, bands)
        crossings[raw.stem] = events
        plotting[stage, input_map] = spline(np.linspace(0., 1., 2001))
        tasks.append(dict(stage=stage, layout_id=0, input_map=input_map,
                          terrain=str((FIXTURE / f"map_{input_map}.npz").relative_to(ROOT)),
                          start_xy_yaw=json.dumps(start.tolist()), goal_xy_yaw=json.dumps(goal.tolist()),
                          fixture_endpoints_accepted=True, known_feasible=True, source_seed=SEED,
                          generated=True, raw_file=f"paths/{raw.name}", instrumented_query_s=elapsed,
                          native_replay_max_error_m=error, crossings_at_x_zero=json.dumps(events)))
        expected_assessments = ("flat",) if input_map == "flat" else ("A", "B")
        for step in SPACINGS:
            # Integrate the speed of the original spline and invert the monotone arc-length table.
            arc_grid = np.linspace(0., s[-1], 1 + int(np.ceil(s[-1]/step)))
            us = np.unique(np.r_[np.interp(arc_grid, s, u), spline.t])
            arc = np.interp(us, u, s)
            assert np.max(np.diff(arc)) <= step + 1e-8
            xy, first, second = spline(us), d1(us), d2(us)
            yaw = np.arctan2(first[:, 1], first[:, 0])
            for eval_map in expected_assessments:
                field, mask = maps[eval_map]["yaw_v5_esdf"], maps[eval_map]["vehicle_center_mask"]
                projection = support_margin(xy, yaw, eval_map)
                margin = _sample_cost_map_at_xy_yaw(torch.tensor(xy[None], dtype=torch.float32),
                    torch.tensor(yaw[None], dtype=torch.float32), torch.from_numpy(field),
                    MAP_CONFIG.cost_map_info(), "cpu")[0].numpy()
                esdf_xy, rect_xy = xy[np.argmin(margin)], xy[np.argmin(projection)]
                for limit in LIMITS:
                    res = audit_native_samples(xy, first, second, yaw, arc, start, goal, field, mask, limit,
                                               dense_abs_curvature=kappa)
                    blocked = proof["block_proofs"].get(eval_map, {}).get("blocked_branch")
                    status, selected_safe_branch = grade_terrain_branch(events, res["forbidden_ok"], blocked)
                    rows.append(dict(stage=stage, input_map=input_map, eval_map=eval_map, step_m=step,
                                     terrain_branch_status=status, selected_terrain_safe_branch=selected_safe_branch,
                                     curvature_limit_m_inv=limit, arc_length_m=float(s[-1]), samples=len(xy),
                                     branch_at_x0=",".join(e["region"] for e in events),
                                     x0_crossing_y_m=",".join("%.7f" % e["y_m"] for e in events),
                                     max_curvature_x_m=peak_xy[0], max_curvature_y_m=peak_xy[1],
                                     min_rect_margin_m=float(np.min(projection)), min_rect_x_m=rect_xy[0],
                                     min_rect_y_m=rect_xy[1], min_esdf_x_m=esdf_xy[0], min_esdf_y_m=esdf_xy[1],
                                     failed_gates=" ".join(k for k,v in res.items()
                                                           if k.endswith("_ok") and k!="joint_ok" and not v),
                                     **res))
    for stage in CHECKPOINTS:
        dist = np.linalg.norm(plotting[stage,"A"] - plotting[stage,"B"], axis=1)
        paired[stage] = dict(A_B_max_pointwise_distance_same_spline_parameter_m=float(dist.max()),
                             A_B_mean_pointwise_distance_same_spline_parameter_m=float(dist.mean()),
                             A_B_signed_change_crossing_y_m=(crossings[stage+"_B"][0]["y_m"]
                                     - crossings[stage+"_A"][0]["y_m"])
                             if len(crossings[stage+"_B"]) == len(crossings[stage+"_A"]) == 1 else None)
    # If a finer audit flips any gate this run cannot yet be accepted.
    seen = {}
    for row in rows:
        key = row["stage"], row["input_map"], row["eval_map"], row["curvature_limit_m_inv"]
        gates = {k:v for k,v in row.items() if k.endswith("_ok")}
        if key in seen:
            assert seen[key] == gates, (key, gates, seen[key])
        seen[key] = gates
    for stage in CHECKPOINTS:
        own_slopes = [r for r in rows if r["stage"] == stage and r["step_m"] == min(SPACINGS)
                      and r["curvature_limit_m_inv"] == 1.6 and r["input_map"] == r["eval_map"] != "flat"]
        assessable = [r for r in own_slopes if r["selected_terrain_safe_branch"] is not None]
        paired[stage]["terrain_branch_assessment"] = dict(
            slope_paths=len(own_slopes), xy_admissible_single_branch=len(assessable),
            safe_branch_selections=sum(r["selected_terrain_safe_branch"] for r in assessable),
            safe_branch_rate=(sum(r["selected_terrain_safe_branch"] for r in assessable) / len(assessable)
                              if assessable else None),
            marginal_pose_stability_passes=sum(r["stability_ok"] for r in own_slopes),
            end_to_end_joint_passes=sum(r["joint_ok"] for r in own_slopes),
        )
    write_csv(output / "tasks.csv", tasks)
    write_csv(output / "results.csv", rows)
    overview(output, maps, plotting)
    return dict(output_curve_count=len(tasks), evaluations=len(rows), all_gates_agree_across_arc_steps=True,
                crossings_by_path=crossings, same_source_response=paired,
                max_native_replay_error_m=max(t["native_replay_max_error_m"] for t in tasks))


def overview(output, maps, curves):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 5.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.19, top=.91, hspace=.18, wspace=.05)
    colors = ["#707985", "#f5b682", "#e1f0e4"]
    cmap = ListedColormap(colors)
    refs = {}
    for side in ("upper", "lower"):
        with np.load(FIXTURE / f"reference_{side}.npz") as ref:
            refs[side] = ref["xy"]
    for i, stage in enumerate(CHECKPOINTS):
        for j, name in enumerate(NAMES):
            ax, layers = axes[i,j], maps[name]
            east = layers["yaw_v5_esdf"][:, :, MAP_CONFIG.yaw_bins//2]
            cat = np.where(layers["vehicle_center_mask"] < .5, 0, np.where(east > 0, 2, 1))
            ax.imshow(cat, extent=(-10,10,-10,10), origin="lower", cmap=cmap, vmin=0, vmax=2,
                      interpolation="nearest")
            for ref in refs.values():
                ax.plot(*ref.T, lw=1.4, color="#252a2d", linestyle="--")
            ax.plot(*curves[stage,name].T, lw=2.3, color="#005bba")
            ax.scatter([-8,8], [0,0], c="white", s=19, edgecolors="#142d40", zorder=4)
            ax.axvline(0., color="#30363a", ls=":", lw=.8)
            ax.set(xlim=(-9.5,9.5), ylim=(-4.2,4.2), aspect="equal")
            if i == 0:
                ax.set_title({"flat":"Flat · either route", "A":"Map A · upper route", "B":"Map B · lower route"}[name])
            if j == 0:
                ax.set_ylabel(f"Stage {i+1}\nWorld y (m)")
            if i == 1:
                ax.set_xlabel("World x (m)")
    handles = [Line2D([0],[0],color="#005bba",label="Raw model path",lw=2.3),
               Line2D([0],[0],ls="--",color="#252a2d",label="Reference routes"),
               Patch(color=colors[0],label="Forbidden"), Patch(color=colors[1],label="Unstable facing east"),
               Patch(color=colors[2],label="Stable facing east")]
    fig.legend(handles=handles, ncol=5, loc="lower center", fontsize=9, frameon=False)
    fig.savefig(output / "paths.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory for the six raw outputs")
    parser.add_argument("--score-captured", type=Path, help="Score six existing raw outputs; no inference")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for item in output.iterdir():
        if item.name == "input_contract.json" or (item.name == "paths" and item.is_dir() and not any(item.iterdir())):
            continue
        raise FileExistsError(f"Output directory already contains {item}")
    torch.set_num_threads(1)
    proof = json.loads((FIXTURE / "proof.json").read_text())
    start, goal = (np.float32(proof[k]) for k in ("start", "goal"))
    if args.score_captured is None:
        (output / "paths").mkdir(exist_ok=True)
        files = capture(output, start, goal)
    else:
        files = [args.score_captured / "paths" / f"{stage}_{name}.npz" for stage in CHECKPOINTS for name in NAMES]
        (output / "paths").symlink_to((args.score_captured / "paths").resolve(), target_is_directory=True)
    checks = check_matched_inputs(files)
    scores = score(output, files, proof, start, goal)
    config = SAFETY_COST_CONFIG
    manifest = dict(kind="single_layout_controlled_route_choice_diagnostic", fixture=str(FIXTURE.relative_to(ROOT)),
                    solver="pmf_onestep", source_seed=SEED, layout_id=0, path_id=0,
                    map_noise_seed=SEED + MASK_NOISE_SEED_OFFSET, device="cpu", torch_threads=torch.get_num_threads(),
                    torch_version=str(torch.__version__), hardware_timing="instrumented single draw; no timing benchmark",
                    stages={stage:str(p.relative_to(ROOT)) for stage,p in CHECKPOINTS.items()},
                    raw_sources=str(args.score_captured) if args.score_captured else "this run",
                    new_forward_calls_in_this_run=0 if args.score_captured else checks["actual_total_forwards"],
                    inference_entry="deployment.inference.PathMeanFlowPlanner.plan with TerrainMap.crop (world normals)",
                    gate="yaw-v5 field > 0, one vehicle-center mask, forward regular spline, both endpoint poses",
                    h_a_b_m=[config.stability_h_meters, config.stability_a_meters, config.stability_b_meters],
                    yaw_bins=MAP_CONFIG.yaw_bins, h_a_b_ratio="15:9:9.1", curvature_limits_m_inv=LIMITS,
                    position_tol_m=.2, yaw_tol_rad=[config.start_yaw_tolerance_rad, config.goal_yaw_tolerance_rad],
                    max_arc_steps_m=SPACINGS, scoring_condition="frozen ESDF and vehicle-center mask",
                    endpoint_set="Directed poses from preflight proof; all three accepted, all have witnesses",
                    min_rect_margin="analytic surface projection, separate from frozen hard yaw-v5 gate",
                    input_checks=checks, scoring_checks=scores)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["input_checks"], indent=2))


if __name__ == "__main__":
    main()
