"""Predeclared pilot fit of effective support geometry, not physical dimensions."""

import argparse
import json
from pathlib import Path

import numpy as np

from geometry.scout import SCOUT_GEOMETRY


def calibration_scope():
    return {
        "evidence_label": "pilot_effective_support_calibration_on_smooth_planes",
        "fit_angles_deg": [0, 30, 40, 45, 50],
        "fit_headings_plane_deg": [0, 45, 90, 180, 225, 270],
        "validation_angles_deg": [20, 30, 37, 42],
        "validation_headings_plane_deg": [30, 60, 210, 240],
        "modes": {"hold": 0., "straight": .1},
        "settle_sim_s": 1., "measure_sim_s": 3.,
        "max_settle_drift_m": .05, "max_settle_speed_mps": .03,
        "max_hold_drift_m": .1, "max_straight_lateral_error_m": .1,
        "max_straight_longitudinal_error_m": .15,
        "max_heading_error_deg": 10., "max_tilt_relative_to_plane_deg": 20.,
        "abort_tangent_distance_m": 1.5, "abort_tilt_relative_to_plane_deg": 50.,
        "platform_size_m": [30., 30., .2], "platform_friction": 1.,
        "fit_rule": "Fix physical h and COM offset; uniformly contract a,b. Largest scale rejecting all fit failures, times a predeclared 0.95 reserve.",
        "parameter_reserve_fraction": .05,
        "boundary_repeats": "One extra trial for last-safe/first-failed angle per fit heading and mode; at most 24 extras.",
        "max_trials": 116,
        "validation_rule": "Frozen fit applied once to held-out heading/angle combinations; no refit on validation.",
        "failure_interpretation": "Operational failures include spontaneous motion, slip/tracking error and attitude instability; do not label all failures as overturning.",
        "resources": "One local headless Gazebo, CPU; no training, inference or final test.",
        "sensor_outputs": "Disabled in a derived URDF only; mass, collision, joints, drive plugin and contact tags unchanged.",
        "limitations": "Short smooth-plane trials at 0/.1 m/s; not rough-terrain, turning or long-duration safety certification.",
    }


def fit_cases(scope):
    return [{"split": "fit", "angle_deg": angle, "heading_plane_deg": heading, "mode": mode, "repeat": 0}
            for angle in scope["fit_angles_deg"] for heading in scope["fit_headings_plane_deg"]
            for mode in scope["modes"]]


def validation_cases(scope):
    return [{"split": "validation", "angle_deg": angle, "heading_plane_deg": heading, "mode": mode, "repeat": 0}
            for angle in scope["validation_angles_deg"] for heading in scope["validation_headings_plane_deg"]
            for mode in scope["modes"]]


def boundary_repeats(rows, scope):
    result = []
    for heading in scope["fit_headings_plane_deg"]:
        for mode in scope["modes"]:
            trials = sorted([r for r in rows if r["heading_plane_deg"] == heading and r["mode"] == mode],
                            key=lambda r: r["angle_deg"])
            failures = [r for r in trials if not r["passed"]]
            if failures:
                first = failures[0]
                selected = [first]
                safe_before = [r for r in trials if r["passed"] and r["angle_deg"] < first["angle_deg"]]
                if safe_before:
                    selected.append(safe_before[-1])
            else:
                selected = trials[-1:]
            result.extend({**{k: r[k] for k in ("split", "angle_deg", "heading_plane_deg", "mode")},
                           "repeat": 1} for r in selected)
    return result


def gravity_projection(angle_deg, heading_plane_deg):
    """Body-plane heading: Ry(slope) Rz(heading); not world-XY yaw."""
    g = SCOUT_GEOMETRY
    slope, heading = np.deg2rad([angle_deg, heading_plane_deg])
    return np.array([g.com_base_xyz_m[0] + g.com_height_flat_ground_m*np.tan(slope)*np.cos(heading),
                     g.com_base_xyz_m[1] - g.com_height_flat_ground_m*np.tan(slope)*np.sin(heading)])


def predicted_safe(row, parameters):
    projection = np.abs(gravity_projection(row["angle_deg"], row["heading_plane_deg"]))
    return bool(projection[0] < parameters["a_m"] and projection[1] < parameters["b_m"])


def fit_effective_parameters(rows, scope):
    fit = [r for r in rows if r["split"] == "fit" and r["valid_reset"]]
    if any(not r["passed"] for r in fit if r["angle_deg"] == 0):
        return {"status": "invalid_flat_baseline", "parameters": None}
    failed = [r for r in fit if not r["passed"]]
    if not failed:
        return {"status": "unidentified_no_fit_failure", "parameters": None}
    g = SCOUT_GEOMETRY
    half = np.array([g.contact_center_half_x_m, g.contact_center_half_y_m])
    critical = min(float((np.abs(gravity_projection(r["angle_deg"], r["heading_plane_deg"]))/half).max())
                   for r in failed)
    scale = min(1., critical)*(1-scope["parameter_reserve_fraction"])
    parameters = {"h_m": g.com_height_flat_ground_m,
                  "a_m": g.contact_center_half_x_m*scale,
                  "b_m": g.contact_center_half_y_m*scale,
                  "uniform_support_scale": scale,
                  "com_xy_m": list(g.com_base_xyz_m[:2]),
                  "meaning": "Effective support predicate only; do not shrink actual collision body or wheelbase"}
    return {"status": "fit_complete", "parameters": parameters, "first_unsafe_acceptance_scale": critical,
            "fit_confusion": confusion(fit, parameters)}


def confusion(rows, parameters):
    valid = [r for r in rows if r["valid_reset"]]
    accepted = [r for r in valid if predicted_safe(r, parameters)]
    return {"trials": len(rows), "valid_trials": len(valid), "observed_passed": sum(r["passed"] for r in valid),
            "predicted_safe": len(accepted), "predicted_safe_actual_failed": sum(not r["passed"] for r in accepted),
            "predicted_unsafe_actual_passed": sum(r["passed"] and not predicted_safe(r, parameters) for r in valid)}


def plot_projection_trials(payload, result, destination):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    for split, ax in zip(("fit", "validation"), axes):
        grouped = {}
        for row in payload["trials"]:
            if row["split"] == split and row["valid_reset"]:
                grouped.setdefault((row["angle_deg"], row["heading_plane_deg"]), []).append(row)
        for all_passed, color, marker, label in ((True, "#299447", "o", "All observed modes/repeats passed"),
                                                 (False, "#d95136", "x", "At least one operational failure")):
            points = np.array([gravity_projection(*key) for key, rows in grouped.items()
                               if all(r["passed"] for r in rows) == all_passed])
            if len(points):
                ax.scatter(points[:, 0], points[:, 1], color=color, marker=marker, s=40, label=label)
        for params, color, linestyle, label in ((result["geometric_reference"]["parameters"], "#777777", "--", "Physical contact rectangle"),
                                                 (result["fit"]["parameters"], "#155f96", "-", "Fitted effective support")):
            if params is not None:
                ax.add_patch(Rectangle((-params["a_m"], -params["b_m"]), 2*params["a_m"], 2*params["b_m"],
                                       fill=False, edgecolor=color, linestyle=linestyle, linewidth=1.8, label=label))
        ax.set(xlabel="Gravity projection in body x (m)", ylabel="Gravity projection in body y (m)",
               title=split.capitalize(), xlim=(-.32, .32), ylim=(-.34, .34))
        ax.set_aspect("equal")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, loc="lower left")
    figure.suptitle("Pilot only: smooth planes, hold / 0.1 m/s straight, 3 s measurement", fontsize=10)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads((args.results_dir/"trials.json").read_text())
    fit = fit_effective_parameters(payload["trials"], payload["scope"])
    frozen_fit = payload.get("frozen_fit_before_validation")
    if frozen_fit is not None and frozen_fit != fit:
        raise ValueError("Fit changed after validation; do not report a held-out admission")
    validation = [r for r in payload["trials"] if r["split"] == "validation"]
    g = SCOUT_GEOMETRY
    geometric = {"h_m": g.com_height_flat_ground_m, "a_m": g.contact_center_half_x_m, "b_m": g.contact_center_half_y_m}
    result = {"fit": fit, "geometric_reference": {"parameters": geometric,
              "all_trials_confusion": confusion(payload["trials"], geometric)},
              "validation": None, "pilot_admitted": False,
              "limitations": payload["scope"]["limitations"]}
    if fit["parameters"] is not None:
        result["validation"] = confusion(validation, fit["parameters"])
        v = result["validation"]
        expected = len(validation_cases(payload["scope"]))
        result["pilot_admitted"] = (v["valid_trials"] == expected and v["predicted_safe"] > 0
                                      and v["predicted_safe_actual_failed"] == 0)
    (args.results_dir/"calibration.json").write_text(json.dumps(result, indent=2)+"\n")
    plot_projection_trials(payload, result, args.results_dir/"support_fit.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
