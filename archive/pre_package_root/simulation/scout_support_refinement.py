"""Refine a low-speed slope envelope; keep physical support separate from slip.

The previous pilot, including its failed validation, is development evidence.
New validation is generated only after the candidate is frozen.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from geometry.scout import SCOUT_GEOMETRY
from simulation.scout_support_calibration import calibration_scope, confusion, predicted_safe


def refinement_scope():
    return {**calibration_scope(),
            "evidence_label": "refinement_low_speed_smooth_plane_envelope",
            "development_angles_deg": [39., 40., 41.],
            "development_headings_deg": list(range(0, 360, 45)),
            "angle_reserve_deg": 1.,
            "max_trials": 88,
            "previous_pilot_role": "All 116 previous trials, including previous validation, are now development evidence only.",
            "fit_rule": "Highest all-passing development slope below every development failure, minus 1 degree. Keep physical h/a/b plus slope cap. Also derive maximum-area effective rectangle contained in that radial bound.",
            "validation_rule": "Freeze parameters before 40 new trials. No refit using new validation.",
            "failure_interpretation": "Same operational tolerances as pilot; no relaxation and no claim of universal safety."}


def development_plan():
    scope = refinement_scope()
    cases = [{"split": "development", "angle_deg": angle, "heading_plane_deg": heading,
              "mode": mode, "repeat": 0}
             for angle in scope["development_angles_deg"]
             for heading in scope["development_headings_deg"] for mode in scope["modes"]]
    return {"scope": scope, "cases": cases}


def maximum_area_rectangle(slope_cap_deg):
    """Maximize a*b s.t. (a+abs(COM_x))^2+b^2 <= (h*tan(cap))^2.

    COM_y is zero for this Scout; physical half-spans do not bind in this range.
    Thus every accepted projection maps to slope <= cap, for every heading.
    """
    g = SCOUT_GEOMETRY
    radius = g.com_height_flat_ground_m*np.tan(np.deg2rad(slope_cap_deg))
    offset = abs(g.com_base_xyz_m[0])
    far_x = (offset+np.sqrt(offset**2+8*radius**2))/4
    a = far_x-offset
    b = np.sqrt(radius**2-far_x**2)
    return {"h_m": g.com_height_flat_ground_m, "a_m": float(a), "b_m": float(b),
            "slope_cap_deg": float(slope_cap_deg), "com_xy_m": list(g.com_base_xyz_m[:2]),
            "meaning": "Maximum-area effective support rectangle within the measured conservative radial envelope; not real collision geometry"}


def fit_candidate(previous, development):
    scope = development["scope"]
    rows = previous["trials"]+development["trials"]
    if any(not r["valid_reset"] for r in rows):
        raise ValueError("Invalid trial reset; do not fit")
    failures = [r["angle_deg"] for r in rows if not r["passed"]]
    if not failures:
        raise ValueError("No failure boundary identified")
    first_failure = min(failures)
    eligible = []
    for angle in scope["development_angles_deg"]:
        at_angle = [r for r in development["trials"] if r["angle_deg"] == angle]
        if len(at_angle) != 16:
            raise ValueError("Incomplete development angle")
        if angle < first_failure and all(r["passed"] for r in at_angle):
            eligible.append(angle)
    if not eligible:
        raise ValueError("No all-passing development angle below first failure; do not freeze a candidate")
    observed_safe = max(eligible)
    cap = observed_safe-scope["angle_reserve_deg"]
    g = SCOUT_GEOMETRY
    return {"observed_all_passed_slope_deg": observed_safe,
            "first_observed_failure_slope_deg": first_failure,
            "angle_reserve_deg": scope["angle_reserve_deg"],
            "recommended": {"h_m": g.com_height_flat_ground_m,
                            "a_m": g.contact_center_half_x_m, "b_m": g.contact_center_half_y_m,
                            "slope_cap_deg": cap, "max_tested_command_speed_mps": .1,
                            "meaning": "Physical support rectangle AND separate operational slope cap; hold/straight only"},
            "rectangle_only": maximum_area_rectangle(cap)}


def validation_plan(candidate):
    cap = candidate["recommended"]["slope_cap_deg"]
    p = candidate["rectangle_only"]
    # Gravity-relative farthest corner for positive COM offset. Independent
    # headings chosen from geometry, not validation outcomes, stress the corner.
    corner = np.rad2deg(np.arctan2(p["b_m"], p["a_m"]+abs(p["com_xy_m"][0])))
    corners = [float(corner), float(180-corner), float(180+corner), float(360-corner)]
    scope = refinement_scope()
    cases = [{"split": "validation", "angle_deg": float(angle), "heading_plane_deg": heading,
              "mode": mode, "repeat": 0}
             for angle in (cap-3., cap-.5, cap+.5) for heading in corners for mode in scope["modes"]]
    cases += [{"split": "validation", "angle_deg": float(cap), "heading_plane_deg": heading,
               "mode": mode, "repeat": 0}
              for heading in (15., 75., 105., 165., 195., 255., 285., 345.) for mode in scope["modes"]]
    return {"scope": scope, "frozen_candidate": candidate, "cases": cases}


def joint_safe(row, parameters):
    return predicted_safe(row, parameters) and row["angle_deg"] <= parameters["slope_cap_deg"]


def joint_confusion(rows, parameters):
    valid = [r for r in rows if r["valid_reset"]]
    accepted = [r for r in valid if joint_safe(r, parameters)]
    return {"trials": len(rows), "valid_trials": len(valid), "observed_passed": sum(r["passed"] for r in valid),
            "predicted_safe": len(accepted), "predicted_safe_actual_failed": sum(not r["passed"] for r in accepted),
            "predicted_unsafe_actual_passed": sum(r["passed"] and not joint_safe(r, parameters) for r in valid)}


def plot_envelope(root, candidate, previous, development, validation):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    from simulation.scout_support_calibration import gravity_projection

    g = SCOUT_GEOMETRY
    p = candidate["rectangle_only"]
    radius = p["h_m"]*np.tan(np.deg2rad(p["slope_cap_deg"]))
    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, title, rows in zip(axes, ("Development (old pilot + new boundary trials)", "New frozen-candidate validation"),
                               (previous["trials"]+development["trials"], validation["trials"])):
        for passed, color, marker in ((True, "#299447", "o"), (False, "#d95136", "x")):
            points = np.array([gravity_projection(r["angle_deg"], r["heading_plane_deg"])
                               for r in rows if r["valid_reset"] and r["passed"] == passed])
            if len(points):
                ax.scatter(points[:, 0], points[:, 1], color=color, marker=marker, s=25,
                           label="Observed pass" if passed else "Observed operational failure")
        ax.add_patch(Rectangle((-g.contact_center_half_x_m, -g.contact_center_half_y_m),
                               2*g.contact_center_half_x_m, 2*g.contact_center_half_y_m,
                               fill=False, edgecolor="#777777", linestyle="--", label="Physical support"))
        ax.add_patch(Circle(g.com_base_xyz_m[:2], radius, fill=False, edgecolor="#be791b", linewidth=1.8,
                            label="Operational slope cap"))
        ax.add_patch(Rectangle((-p["a_m"], -p["b_m"]), 2*p["a_m"], 2*p["b_m"],
                               fill=False, edgecolor="#155f96", linewidth=1.8, label="Maximum-area effective rectangle"))
        ax.set(xlim=(-.31, .31), ylim=(-.33, .33), aspect="equal", title=title,
               xlabel="Gravity projection body x (m)", ylabel="Gravity projection body y (m)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, loc="lower left")
    figure.suptitle("Pilot only: unchanged tolerances, smooth planes, hold / 0.1 m/s straight", fontsize=10)
    figure.tight_layout()
    figure.savefig(root/"envelope.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "freeze", "analyze"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=Path("simulation/diagnostics/scout_support_calibration_20261019/trials.json"))
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "plan":
        result = development_plan()
        destination = root/"development_plan.json"
    elif args.action == "freeze":
        previous = json.loads(args.previous.read_text())
        development = json.loads((root/"development/trials.json").read_text())
        result = validation_plan(fit_candidate(previous, development))
        destination = root/"validation_plan.json"
    else:
        plan = json.loads((root/"validation_plan.json").read_text())
        candidate = plan["frozen_candidate"]
        payload = json.loads((root/"validation/trials.json").read_text())
        if payload["explicit_plan"] != plan:
            raise ValueError("Validation candidate/plan changed after execution")
        rows = payload["trials"]
        key = lambda r: (r["split"], r["angle_deg"], r["heading_plane_deg"], r["mode"], r["repeat"])
        if sorted(map(key, rows)) != sorted(map(key, plan["cases"])):
            raise ValueError("Incomplete or mismatched validation")
        joint = joint_confusion(rows, candidate["recommended"])
        rectangle = confusion(rows, candidate["rectangle_only"])
        previous = json.loads(args.previous.read_text())
        development = json.loads((root/"development/trials.json").read_text())
        if fit_candidate(previous, development) != candidate:
            raise ValueError("Development-only fit no longer matches the frozen validation candidate")
        old_rows = previous["trials"]+development["trials"]
        admitted = lambda stats: stats["valid_trials"] == 40 and stats["predicted_safe"] > 0 and stats["predicted_safe_actual_failed"] == 0
        result = {"candidate": candidate, "joint_validation": joint, "rectangle_validation": rectangle,
                  "development_joint": joint_confusion(old_rows, candidate["recommended"]),
                  "development_rectangle": confusion(old_rows, candidate["rectangle_only"]),
                  "joint_pilot_admitted": admitted(joint), "rectangle_pilot_admitted": admitted(rectangle),
                  "limitations": plan["scope"]["limitations"]}
        plot_envelope(root, candidate, previous, development, payload)
        destination = root/"refinement.json"
    destination.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
