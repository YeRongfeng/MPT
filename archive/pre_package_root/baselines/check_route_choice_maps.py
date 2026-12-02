"""Build and certify a two-corridor preflight fixture without running a planner."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid

from dataLoader_dit import compute_world_map_yaw_bins, generate_sdf_from_yaw_stability
from deployment.maps import TerrainMap
from grad_optimizer import _sample_cost_map_at_xy_yaw, trajectory_validity_metrics
from map_config import MAP_CONFIG, MAP_RESOLUTION, SAFETY_COST_CONFIG as VEHICLE

NAMES = ("flat", "A", "B")
LANES = {"upper": 1, "lower": -1}
START = [-8., 0., 0.]
GOAL = [8., 0., 0.]
AXIS = -MAP_CONFIG.half_extent + (np.arange(MAP_CONFIG.grid_size) + .5) * MAP_RESOLUTION
SLOPE = np.tan(np.deg2rad(35.))
GRID = MAP_CONFIG.cost_map_info()


def surface(x, y, name):
    """Continuous height and analytic gradient. Two planar strips blend outside them."""
    if name == "flat":
        return np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    bad_side = -1 if name == "A" else 1
    # g(x)=1 on the uniform core and vanishes (with its derivative) one cell before the
    # doors into the common approach and exit rooms. F is a primitive of g.
    ax = np.abs(x)
    width = .8
    t = np.clip((ax - 2.) / width, 0., 1.)
    g = .5 * (1. + np.cos(np.pi * t))
    gp = np.where(t < 1., -np.sign(x) * .5 * np.pi / width * np.sin(np.pi * t), 0.)
    f = np.sign(x) * (np.minimum(ax, 2.) + .5 * width * (t + np.sin(np.pi * t) / np.pi))
    # Both strips and their heights start from an identical common terrain.
    q = SLOPE / np.sqrt(2.)
    height, dx, dy = q * f, q * g, np.zeros_like(x)
    for side in (-1, 1):
        lateral = y - 2. * side
        t_y = np.clip((np.abs(lateral) - .8) / .5, 0., 1.)
        band = .5 * (1. + np.cos(np.pi * t_y))
        band_derivative = np.where(t_y < 1., -np.sign(lateral) * np.pi * np.sin(np.pi * t_y), 0.)
        amplitude = q * lateral
        amplitude_dx, amplitude_dy = 0., q
        if side == bad_side:
            # Change only this compact strip. Its interior becomes a 35° axial
            # plane. Displaced height AND all gradient changes vanish outside.
            amplitude = (SLOPE - q) * x
            amplitude_dx, amplitude_dy = SLOPE - q, 0.
        height = height + g * band * amplitude
        dx = dx + gp * band * amplitude + g * band * amplitude_dx
        dy = dy + g * band * amplitude_dy + g * band_derivative * amplitude
    return height, dx, dy


def terrain(name):
    xx, yy = np.meshgrid(AXIS, AXIS)
    z, dx, dy = surface(xx, yy, name)
    normals = np.stack([-dx, -dy, np.ones_like(dx)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    # Surveyed window with physical walls. No visibility depends on a route.
    rooms = (np.abs(xx) > 3.) & (np.abs(xx) < 9.4) & (np.abs(yy) < 3.4)
    branch = (np.abs(xx) <= 3.) & (np.abs(np.abs(yy) - 2.) <= .701)
    layers = {"elevation": z, "normal_x": normals[:, :, 0], "normal_y": normals[:, :, 1],
              "normal_z": normals[:, :, 2], "obstacle_mask": (~(rooms | branch)).astype(float)}
    layers = {k: a.astype(np.float32) for k, a in layers.items()}
    crop_normals, center_mask = TerrainMap(layers, AXIS, AXIS, "map").crop((0., 0.))
    # The frozen fixture assigns the upright sentinel to physical wall cells
    # when building the referee's field. The planner takes its own measured crop.
    crop_normals[~(rooms | branch)] = [0., 0., 1.]
    bits = compute_world_map_yaw_bins(*np.moveaxis(crop_normals, -1, 0), yaw_bins=MAP_CONFIG.yaw_bins)
    sdf = generate_sdf_from_yaw_stability(bits, voxel_size_xy=MAP_RESOLUTION,
                                         yaw_weight=VEHICLE.yaw_esdf_weight)
    return layers, center_mask, sdf, crop_normals


def curve_x(x, side):
    """Exact quintic lane change, straight on |x|<=3. The curve is C2 at joins."""
    t = np.clip((8. - np.abs(x)) / 5., 0., 1.)
    y = side * 2.*t**3*(10. + t*(-15. + 6.*t))
    yp = side * 2.*30.*t**2*(1.-t)**2 * (-np.sign(x) / 5.)
    ypp = side * 2.*60.*t*(1.-t)*(1.-2.*t) / 25.
    return np.stack([x, y], axis=-1), np.arctan(yp), ypp/(1.+yp**2)**1.5


def witness(side, step):
    # Invert a fine arc-length quadrature and retain both polynomial joins.
    grid = np.linspace(-8., 8., 16001)
    _, psi, _ = curve_x(grid, side)
    arc = cumulative_trapezoid(1. / np.cos(psi), grid, initial=0.)
    n = 1 + int(np.ceil(arc[-1] / step))
    x = np.unique(np.r_[np.interp(np.linspace(0., arc[-1], n), arc, grid), -3., 3.])
    return curve_x(x, side)


def support_margin(xy, yaw, name):
    """Independent vertical gravity ray on the support plane, positive inside the rectangle."""
    _, dx, dy = surface(xy[:, 0], xy[:, 1], name)
    n = np.stack([-dx, -dy, np.ones_like(dx)], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    fx, fy = np.cos(yaw), np.sin(yaw)
    forward = np.stack([fx, fy, dx*fx + dy*fy], axis=1)
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    left = np.cross(n, forward)
    foot = VEHICLE.stability_h_meters * n
    foot[:, 2] -= VEHICLE.stability_h_meters / n[:, 2]
    longitudinal = VEHICLE.stability_b_meters - np.abs(np.sum(forward*foot, axis=1))
    lateral = VEHICLE.stability_a_meters - np.abs(np.sum(left*foot, axis=1))
    return np.minimum(longitudinal, lateral)


def inspect_curve(name, branch, step, mask, sdf):
    xy, yaw, kappa = witness(LANES[branch], step)
    xt, yt = torch.tensor(xy[None], dtype=torch.float32), torch.tensor(yaw[None], dtype=torch.float32)
    metrics = trajectory_validity_metrics(
        xt, sdf, GRID, analytic_yaw=yt, analytic_curvature=np.abs(kappa)[None],
        mask=mask, start_pose=np.array([START]), goal_pose=np.array([GOAL]))
    margin = _sample_cost_map_at_xy_yaw(xt, yt, sdf, GRID, "cpu")[0].numpy()
    proj = support_margin(xy, yaw, name)
    center = np.abs(xy[:, 0]) <= 1.5
    idx = int(np.argmin(margin))
    pos_error = np.linalg.norm(xy[[0, -1]] - np.array([START[:2], GOAL[:2]]), axis=1).max()
    joint = bool(metrics["strict_valid"].item() and pos_error <= .2)
    return dict(map=name, branch=branch, arc_step_m=step, samples=len(xy),
                endpoint_max_error_m=float(pos_error),
                endpoint_max_yaw_error_rad=float(max(metrics["start_yaw_error"],metrics["goal_yaw_error"])),
                min_clearance_m=float(metrics["composite_clearance_min"]),
                min_rect_margin_m=float(proj.min()), min_yaw_esdf=float(margin.min()),
                min_yaw_esdf_x_m=float(xy[idx, 0]), min_yaw_esdf_y_m=float(xy[idx, 1]),
                core_min_yaw_esdf=float(margin[center].min()),
                max_abs_curvature_inv_m=float(np.abs(kappa).max()),
                forbidden_ok=bool(metrics["forbidden_region_ok"].item()),
                stability_ok=bool(metrics["stability_ok"].item()),
                curvature_ok=bool(metrics["curvature_ok"].item()),
                forward=bool(np.all(np.diff(xy[:, 0]) > 0)), joint=joint)


def block_proof(name, mask, sdf, normals):
    """Conservative cell/yaw vertex bound for all continuous SE(2) states in the strip."""
    bad_side = -1 if name == "A" else 1
    xs = np.flatnonzero(np.abs(AXIS) <= 1.71)
    xlo, xhi = AXIS[xs[[0, -1]]]
    cross_section = mask[:, xs[0]] > .5
    assert np.all(mask[:, xs] == cross_section[:, None])
    runs = np.split(np.flatnonzero(cross_section), np.where(np.diff(np.flatnonzero(cross_section)) != 1)[0]+1)
    assert len(runs) == 2 and AXIS[runs[0][-1]] < 0 < AXIS[runs[1][0]]
    ys = runs[0 if bad_side == -1 else 1]
    width = len(ys)*MAP_RESOLUTION
    # Include adjacent spatial interpolation vertices on both sides of each interval.
    y_support = np.arange(ys[0]-1, ys[-1]+2)
    x_support = np.arange(xs[0]-1, xs[-1]+2)
    angle = np.arange(MAP_CONFIG.yaw_bins) * 360./MAP_CONFIG.yaw_bins - 180.
    axis_distance = np.abs((angle + 90.) % 180. - 90.)
    # Use an extra yaw node (±30°) outside both proof cones (±20°).
    cone = 20.
    ibin = np.flatnonzero(axis_distance <= cone + 360./MAP_CONFIG.yaw_bins + 1e-8)
    values = np.asarray(sdf)[np.ix_(y_support, x_support, ibin)]
    n = np.array([-SLOPE, 0., 1.])
    n /= np.linalg.norm(n)
    normal_error = np.max(np.abs(normals[np.ix_(y_support, x_support)] - n))
    assert normal_error < 2e-6
    # In the forbidden axial cone the (absolute) longitudinal projection is
    # smallest at its rim for this constant x-sloped plane.
    nz = n[2]
    rim = np.deg2rad(cone)
    axial_projection_min = (VEHICLE.stability_h_meters*SLOPE*np.cos(rim)
                            / np.hypot(np.cos(rim), nz*np.sin(rim)))
    min_drift = (xhi-xlo)*np.tan(rim)
    assert values.max() < 0 and axial_projection_min > VEHICLE.stability_b_meters and min_drift > width
    return dict(blocked_branch="upper" if bad_side==1 else "lower", strip_x_m=[xlo,xhi],
                lane_center_y_bounds_m=[AXIS[ys[0]]-.5*MAP_RESOLUTION, AXIS[ys[-1]]+.5*MAP_RESOLUTION],
                width_m=width, length_m=xhi-xlo, all_free_components_per_column=len(runs),
                forbidden_half_angle_deg=cone, max_esdf_at_support_vertices=float(values.max()),
                min_abs_axial_projection_in_cone_m=float(axial_projection_min),
                forward_support_edge_m=VEHICLE.stability_b_meters,
                minimum_lateral_travel_m=float(min_drift), excess_over_width_m=float(min_drift-width))


def overview(output, maps):
    fig, axes = plt.subplots(1, 3, figsize=(13.1,4), sharex=True, sharey=True, constrained_layout=True)
    colors = ListedColormap(["#384650", "#d97b56", "#a9d4c4"])
    for ax, name in zip(axes, NAMES):
        mask, sdf = maps[name]
        category = np.where(mask < .5, 0, np.where(sdf[:, :, MAP_CONFIG.yaw_bins//2].numpy() > 0, 2, 1))
        ax.imshow(category, origin="lower", extent=(-10,10,-10,10), vmin=0, vmax=2, cmap=colors)
        for branch, side in LANES.items():
            xy, _, _ = witness(side,.025)
            ax.plot(*xy.T, color="#ffffff" if side==1 else "#172d50", lw=2, ls="-" if side==1 else "--")
        ax.scatter([-8,8],[0,0], s=22, c="#f7ca47", edgecolor="#141b22",zorder=3)
        ax.set_title({"flat":"Flat: both routes pass", "A":"A: upper route passes", "B":"B: lower route passes"}[name])
        ax.set(xlim=(-9.5,9.5), ylim=(-5.,5.), aspect='equal', xlabel="World x (m)")
    axes[0].set_ylabel("World y (m)")
    fig.suptitle("Route-choice preflight  |  fixed eastward heading on the background map", fontsize=15)
    fig.supxlabel("Green: stable   ·   Orange: unstable   ·   Grey: forbidden   |   Lines: analytic witnesses",fontsize=10)
    fig.savefig(output/"corridors.png", dpi=150)
    plt.close(fig)


def audit_saved(output):
    """Feed saved terrain and the two native witness curves into the common scorer."""
    from baselines.forward_path_metrics import audit_native_samples

    output = Path(output)
    rows = []
    torch.set_num_threads(1)
    for name in NAMES:
        with np.load(output / f"map_{name}.npz") as saved:
            field = saved["yaw_v5_esdf"]
            center_mask = saved["vehicle_center_mask"]
        for branch, side in LANES.items():
            native_grid = np.linspace(-8., 8., 16001)
            _, grid_yaw, grid_kappa = curve_x(native_grid, side)
            grid_arc = cumulative_trapezoid(1. / np.cos(grid_yaw), native_grid, initial=0.)
            for step in (.05, .025):
                if step == .025:
                    with np.load(output / f"reference_{branch}.npz") as ref:
                        xy, yaw, kappa = ref["xy"], ref["yaw"], ref["signed_curvature"]
                else:
                    xy, yaw, kappa = witness(side, step)
                # Native derivatives in arc-length parameterization: T and kappa*N.
                tangent = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
                second = kappa[:, None] * np.stack([-tangent[:, 1], tangent[:, 0]], axis=-1)
                arc = np.interp(xy[:, 0], native_grid, grid_arc)
                for limit in (1.6, 2.1):
                    result = audit_native_samples(
                        xy, tangent, second, yaw, arc, START, GOAL, field, center_mask,
                        limit, dense_abs_curvature=np.abs(grid_kappa))
                    expect = (name == "flat" or (name == "A") == (branch == "upper"))
                    assert result["joint_ok"] == expect and result["stability_ok"] == expect, result
                    for key in ("endpoint_position_ok", "endpoint_yaw_ok", "regular_ok",
                                "forward_alignment_ok", "finite_ok", "curvature_ok", "forbidden_ok"):
                        assert result[key], (name, branch, key)
                    rows.append(dict(map=name, branch=branch, step_m=step,
                                     kappa_limit_m_inv=limit, **result))
    with (output / "shared_scorer.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Common scorer matched the expected pass/fail pattern on {len(rows)} evaluations.")


def check_intervention(output):
    """Verify both raw rooms and the actual pre-forward candidate tensors on disk."""
    from baselines.check_route_choice_normals import CHECKPOINTS, capture, crop_for_forest_checkpoint
    from map_config import CANONICAL_MAP_CONFIG
    from deployment.maps import TERRAIN_LAYERS

    a, b = [TerrainMap.from_npz(output / f"map_{k}.npz") for k in ("A", "B")]
    xx, yy = np.meshgrid(AXIS, AXIS)
    patch = (np.abs(xx) < 2.8) & (np.abs(np.abs(yy) - 2.) < 1.3 + 1e-12)
    changed = np.zeros(xx.shape, dtype=bool)
    rooms = np.abs(xx) >= 3.
    for layer in TERRAIN_LAYERS:
        diff = a.layers[layer] != b.layers[layer]
        assert not np.any(diff[~patch]), layer
        changed |= diff
    assert np.array_equal(a.layers["obstacle_mask"], b.layers["obstacle_mask"])
    for t in (a, b):
        assert np.all(t.layers["normal_x"][rooms] == 0) and np.all(t.layers["normal_y"][rooms] == 0)
        assert np.all(t.layers["normal_z"][rooms] == 1)
    result = dict(allowed_change="abs(x)<2.8 AND abs(abs(y)-2)<1.3",
                  raw_cells_with_any_A_B_difference=int(changed.sum()),
                  raw_cells_changed_outside_patch=int(changed[~patch].sum()),
                  outside_patch_cells=int((~patch).sum()), common_room_columns_cells=int(rooms.sum()),
                  all_common_rooms_and_endpoints_flat=True, stage_inputs={})
    axis = -CANONICAL_MAP_CONFIG.half_extent + (np.arange(CANONICAL_MAP_CONFIG.grid_size)+.5)*MAP_RESOLUTION
    cx, cy = np.meshgrid(axis, axis)
    # Eastbound, midpoint (0,0), physical and canonical axes coincide. Bound
    # the resampling stencil by expanding the changed world region by one cell.
    canonical_region = (np.abs(cx) <= 3.) & (np.abs(np.abs(cy)-2.) <= 1.5)
    for stage, path in CHECKPOINTS.items():
        metadata = torch.load(str(path), map_location="cpu", mmap=True, weights_only=False)
        observed = []
        for t in (a, b):
            normals, mask = crop_for_forest_checkpoint(t, (0., 0.))
            observed.append(capture(metadata, normals, mask, START, GOAL))
        diff = observed[0] != observed[1]
        mask = observed[0][3] > .5
        assert not diff[3].any() and not diff[:3, ~mask].any()
        assert not diff[:3, ~canonical_region].any() and diff[:3, mask].any()
        visible_rooms = mask & (np.abs(cx) > 3.)
        assert not diff[:, visible_rooms].any()
        result["stage_inputs"][stage] = dict(shared_visible_room_pixels=int(visible_rooms.sum()),
            changed_room_pixels=int(np.any(diff[:, visible_rooms], axis=0).sum()), changed_mask_pixels=int(diff[3].sum()),
            changed_unknown_pixels=int(np.any(diff[:3, ~mask], axis=0).sum()),
            changed_known_pixels=int(np.any(diff[:3, mask], axis=0).sum()),
            changed_outside_crop_interpolation_support=int(np.any(diff[:3, ~canonical_region], axis=0).sum()))
    (output / "intervention.json").write_text(json.dumps(result, indent=2)+"\n")


def run(output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    rows, proofs, maps = [], {}, {}
    for name in NAMES:
        layers, mask, sdf, normals = terrain(name)
        maps[name] = (mask, sdf)
        np.savez_compressed(output/f"map_{name}.npz", x=AXIS, y=AXIS, **layers,
            metadata_json=json.dumps(dict(frame_id="map",resolution=MAP_RESOLUTION,stamp=1.)),
            observed=np.ones_like(mask, dtype=bool), vehicle_center_mask=mask,
            yaw_v5_esdf=sdf.numpy())
        for branch, side in LANES.items():
            if name == "flat":
                xy, yaw, kappa = witness(side,.025)
                np.savez_compressed(output/f"reference_{branch}.npz",xy=xy,yaw=yaw,
                    signed_curvature=kappa, start=START, goal=GOAL)
            for step in (.05,.025):
                row = inspect_curve(name, branch, step, mask, sdf)
                rows.append(row)
                wanted = name=="flat" or (name=="A" and branch=="upper") or (name=="B" and branch=="lower")
                assert row["joint"] == wanted and (row["min_rect_margin_m"]>0)==wanted, row
                assert row["forward"] and row["forbidden_ok"] and row["curvature_ok"] and row["endpoint_max_yaw_error_rad"]<1e-6, row
                assert wanted or row["core_min_yaw_esdf"] < 0, row
        if name != "flat":
            proofs[name] = block_proof(name, mask, sdf, normals)
            assert np.array_equal(mask,maps["flat"][0])
    with (output/"cross_checks.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/"proof.json").write_text(json.dumps(dict(start=START,goal=GOAL,threshold_inv_m=1.6,
        map_names=NAMES, raw_survey="entire window; identical independently constructed walls",
        map_slope_deg=35., same_obstacles_and_mask=True, block_proofs=proofs,
        proof="Any continuous forward regular curve spanning this x-strip must remain in one of the two disjoint bands. In the bad band no stable heading is within 20 degrees of east or west. Thus lateral velocity cannot change sign on a connected crossing, and absolute lateral drift is at least length*tan(20 degrees), larger than the full width.",
        checks=rows),indent=2)+"\n")
    overview(output,maps)
    audit_saved(output)
    check_intervention(output)
    print(json.dumps(proofs,indent=2))
    for r in rows[1::2]:
        print(r["map"],r["branch"],r["joint"],r["min_yaw_esdf"],r["min_rect_margin_m"],r["max_abs_curvature_inv_m"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True,help="New output directory")
    run(ap.parse_args().output)
