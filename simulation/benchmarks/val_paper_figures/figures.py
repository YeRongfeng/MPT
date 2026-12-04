"""Render the unified development-set comparison and the four audited replays."""

from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np

from simulation.benchmarks.val_stage2_ablation.comparison.figures import (
    BOX_COLOR, DPI, FIGURE_STYLE, HYBRID_COLOR, INK, NODATA, overlay,
)
from simulation.benchmarks.val_stage2_ablation.comparison.summarize import check_records, stats

from .replay import (
    ABA, ASTAR, CFM, DDIM, DET, HERE, HYBRID, K1, MODE, OURS, VALIDATION, SCENES, STRICT,
    COMPARISON_RUN, UNEVEN, WORK, neural_record, pmf_record, scene_obstacles, screen_records,
)

SECONDARY = "#506578"
TRUNK_COLOR = "#303b43"
BOUNDARY_COLOR = "#456b77"
METHODS = {
    UNEVEN: ("Uneven Planner (1.6)", "#9d732c", "h"),
    HYBRID: ("T-Hybrid A* + Smooth", "#59453c", "s"),
    ASTAR: ("Neural A* + Spline", "#4768ab", "P"),
    DET: ("Det. Spline + S2", "#794ccd", "D"),
    CFM: ("CFM-ODE (NFE=20, Gate@16)", "#64822b", "^"),
    DDIM: ("Spline-DDIM + Guidance (NFE=20, Gate@16)", "#b84f6c", "D"),
    OURS: ("Path MeanFlow (Ours, Hybrid 15000 updates)", HYBRID_COLOR, "*"),
}
SCENE_TITLES = ("Longer T-Hybrid route", "Collision and negative stability margin",
                "Uneven Planner curvature overshoot", "Collision despite passing curvature")
TRACE_STYLE = {
    UNEVEN: ("Uneven Planner (1.6)", "Uneven", "-", 1.7),
    HYBRID: ("T-Hybrid Smooth", "T-Hybrid", "-", 1.8),
    ASTAR: ("Neural A* + Spline", "Neural A*", "-", 1.8),
    DET: ("Det. Spline S2", "Det. S2", "--", 1.7),
    DDIM: ("Spline-DDIM + Guidance", "DDIM", "-", 1.8),
    OURS: ("Path MeanFlow (Ours)", "Ours", "-", 2.8),
}


def collect_results():
    screen = screen_records()
    full_ours = pmf_record("full", 16)
    reference = full_ours[0]
    keys = ABA.task_keys()["full"]
    if list(map(VALIDATION.key, reference)) != keys:
        raise ValueError("Expected the full 1,000-task development set")
    source = COMPARISON_RUN / "astar.json"
    saved = VALIDATION.read(source)
    if (saved["split"], saved["mask_seed"], saved["device"]) != ("val", VALIDATION.SEED, "cpu"):
        raise ValueError(f"Wrong Neural A* protocol in {source}")
    astar = ([row for row in saved["records"] if row["mask_mode"] == MODE], str(source))
    check_records(astar[0], reference, ASTAR)
    k1 = pmf_record("full", 1)
    check_records(k1[0], reference, K1)
    quality = {
        UNEVEN: screen[UNEVEN], HYBRID: screen[HYBRID], ASTAR: astar,
        DET: neural_record(1, "full", reference), CFM: neural_record(5, "full", reference),
        DDIM: neural_record(7, "full", reference), OURS: full_ours,
    }
    return ({method: stats(arm) for method, arm in quality.items()},
            {method: stats(arm) for method, arm in screen.items()}, stats(k1))


def coordinates(quality, timing=None):
    return ((timing or quality)["query_time_ms"]["mean"],
            100 * quality["counts"][STRICT] / quality["n"])


def plot_pareto(quality, screen, k1):
    points = {method: coordinates(arm, screen[ASTAR] if method == ASTAR else None)
              for method, arm in quality.items()}
    k1 = coordinates(k1)
    ref = coordinates(screen[OURS])
    matched = points[HYBRID]
    if ref[1] != matched[1]:
        raise ValueError("Hybrid and T-Hybrid no longer match on 经典基线")
    speedup = round(matched[0] / ref[0], -1)
    full = [point for method, point in points.items() if quality[method]["n"] == 1000] + [k1]
    frontier = [(x, y) for x, y in full
                if not any(a <= x and b >= y and (a, b) != (x, y) for a, b in full)]
    frontier = sorted(frontier)

    with plt.rc_context(FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(12.0, 7.15), facecolor="white")
        fig.subplots_adjust(left=.094, right=.968, top=.83, bottom=.205)
        fig.text(.094, .935, "Latency vs Strict 1.6", fontsize=26, weight="bold")
        fig.text(.094, .886, "Partial Aerial Survey with Unmapped Obstacles · Strict 1.6 Feasibility",
                 color=SECONDARY, fontsize=11.5)
        ax.plot(*zip(*frontier), color="#8297a6", linestyle="--", lw=1.4, zorder=2)
        ax.plot([ref[0], matched[0]], [ref[1]] * 2, color="#8297a6", lw=1.0, zorder=2)
        ax.text(np.sqrt(ref[0] * matched[0]), ref[1] + 1.3,
                f"{speedup:,.0f}× faster at matched {ref[1]:.0f}%",
                va="bottom", ha="center", fontsize=10, color=SECONDARY, weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=5)

        def point(xy, name, color, marker, offset, *, filled=True, size=8, ha="left", detail=""):
            x, y = xy
            timing = f"{x:,.1f}" if x < 500 else f"{x:,.0f}"
            ax.plot(x, y, marker=marker, color=color, linestyle="none", markersize=size,
                    markerfacecolor=color if filled else "white",
                    markeredgewidth=.9 if filled else 1.55, zorder=7)
            ax.annotate(f"{name}\n{y:.1f}% · {timing} ms{detail}", xy, xytext=offset,
                        textcoords="offset points", color=color, fontsize=9.1,
                        ha=ha, va="center", weight="bold" if marker == "*" and filled else "normal",
                        zorder=8)

        point(points[UNEVEN], *METHODS[UNEVEN], (11, 2), filled=False, detail="  (+63 s map setup)")
        point(matched, *METHODS[HYBRID], (0, 16), filled=False, ha="right")
        point(points[ASTAR], *METHODS[ASTAR], (11, 2))
        point(points[DET], *METHODS[DET], (11, -11))
        point(points[CFM], *METHODS[CFM], (10, 3))
        point(points[DDIM], "Spline-DDIM + Guidance\n(NFE=20, Gate@16)", *METHODS[DDIM][1:],
              (10, 13))
        point(points[OURS], METHODS[OURS][0] + "\nGate@16", *METHODS[OURS][1:], (12, -7), size=16)
        point(k1, "Ours · K=1", HYBRID_COLOR, "o", (16, 14))
        point(ref, "Ours (20-task ref)", HYBRID_COLOR, "*", (1, 16), filled=False, size=14)
        ax.set_xscale("log")
        ax.set_xticks([6, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.set(xlim=(5.9, 13200), ylim=(0, 60), ylabel="Strict 1.6 passed (%)")
        ax.set_xlabel("Mean query latency (ms, log scale)", labelpad=9)
        ax.grid(True, which="major", color="#e4e9ed", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        handles = [
            Line2D([], [], marker="o", ls="none", color=INK, label="1,000-task quality"),
            Line2D([], [], marker="o", ls="none", color=INK, markerfacecolor="white",
                   label="20-task reference"),
            Line2D([], [], color="#8297a6", ls="--", label="1,000-task Pareto frontier"),
        ]
        fig.legend(handles=handles, frameon=False, ncol=3, loc="lower left",
                   bbox_to_anchor=(.087, .093), fontsize=9.4)
        fig.text(.094, .049, "CPU for native planners and Neural A*. RTX 2060 for neural generators.",
                 color=SECONDARY, fontsize=8.9)
        fig.text(.094, .025, "Neural A* latency uses the 20-task CPU reference. Setup is reported separately.",
                 color=SECONDARY, fontsize=8.9)
        fig.savefig(HERE / "pareto_7methods_unified.png", dpi=DPI)
        plt.close(fig)


def scene_status(row):
    if not row["found"]:
        return "Gate rej." if row["failure_reason"] == "visible_gate_rejected" else "No path"
    failed = [label for field, label in (("clear_ok", "Collide"), ("stab_ok", "Stab"),
                                         ("curv_1p6_ok", "Curv")) if not row[field]]
    return "PASS" if row[STRICT] else " + ".join(failed) or "Forb / pose"


def info_card(ax, scene, paths):
    rows = []
    for method in (OURS, HYBRID, UNEVEN, ASTAR, DET, DDIM):
        row = scene["methods"][method]
        status = scene_status(row)
        values = (f"κ {row['peak_curvature']:>4.2f}  S {row['min_stability_margin']:+.2f}"
                  if row["found"] else "")
        rows.append(f"{TRACE_STYLE[method][1]:<9} {status:<16} {values}".rstrip())

    text = ax.text(.03, .03, "\n".join(rows), transform=ax.transAxes, color=INK,
                   ha="left", va="bottom", family="DejaVu Sans Mono", fontsize=7.7, zorder=30,
                   bbox=dict(facecolor="white", alpha=.94, edgecolor="none", boxstyle="round,pad=.42"))
    renderer = ax.figure.canvas.get_renderer()
    points = ax.transData.transform(np.concatenate(paths))
    corners = ((.03, .03, "left", "bottom"), (.97, .03, "right", "bottom"),
               (.03, .97, "left", "top"), (.97, .97, "right", "top"))

    def overlap(corner):
        x, y, ha, va = corner
        text.set(position=(x, y), ha=ha, va=va)
        box = text.get_window_extent(renderer).expanded(1.08, 1.18)
        return np.count_nonzero((box.x0 <= points[:, 0]) & (points[:, 0] <= box.x1)
                                & (box.y0 <= points[:, 1]) & (points[:, 1] <= box.y1))

    x, y, ha, va = min(corners, key=overlap)
    text.set(position=(x, y), ha=ha, va=va)


def plot_case(ax, scene, title):
    key = VALIDATION.key(scene)
    task = VALIDATION.task_for(key, MODE)
    terrain = VALIDATION.load_environment(VALIDATION.DATA / "val" / key[0])
    static, extra = scene_obstacles(task, terrain)
    extent = terrain["bounds"]
    ax.imshow(terrain["elevation"], origin="lower", extent=extent, cmap="gist_earth",
              interpolation="bilinear", alpha=.72)
    overlay(ax, ~task.observed_mask, extent, NODATA, .88)
    overlay(ax, static, extent, TRUNK_COLOR, .85)
    overlay(ax, extra, extent, BOX_COLOR, .97)
    if task.mask.min() < .5 < task.mask.max():
        ax.contour(task.mask, origin="lower", extent=extent, levels=[.5],
                   linewidths=.45, colors=[BOUNDARY_COLOR], alpha=.65)

    paths = [np.stack([task.start[:2], task.goal[:2]])]
    for zorder, (method, (_, _, style, width)) in enumerate(TRACE_STYLE.items(), start=5):
        row = scene["methods"][method]
        if not row["found"]:
            continue
        path = np.asarray(row["xy"])
        paths.append(path)
        color = METHODS[method][1]
        line, = ax.plot(*path.T, linestyle=style, color=color, lw=width, zorder=zorder)
        line.set_path_effects([patheffects.Stroke(linewidth=width + .95, foreground="white"),
                               patheffects.Normal()])
    ax.scatter(*task.start[:2], s=44, marker="o", color=INK, edgecolors="white", zorder=20)
    ax.scatter(*task.goal[:2], s=87, marker="*", color=INK, edgecolors="white", zorder=20)
    ax.set_title(f"{title}\n{key[0]} / path_{key[1]}", loc="left", fontsize=11.5,
                 fontweight="bold", pad=9)
    ax.set_xticks(np.arange(-10, 11, 5))
    ax.set_yticks(np.arange(-10, 11, 5))
    ax.set(xlabel="World x (m)", ylabel="World y (m)")
    return paths


def plot_qualitative(scenes):
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(13, 14.5), facecolor="white")
        fig.subplots_adjust(left=.08, right=.968, bottom=.145, top=.881, wspace=.19, hspace=.28)
        fig.text(.08, .962, "Trajectory comparison on four forest scenes", fontsize=24, weight="bold")
        fig.text(.08, .927, "Frozen 经典基线 · Partial aerial survey with unmapped obstacles",
                 color=SECONDARY, fontsize=11)
        paths = [plot_case(ax, scene, title)
                 for ax, scene, title in zip(axes.flat, scenes, SCENE_TITLES, strict=True)]
        fig.canvas.draw()
        for ax, scene, path in zip(axes.flat, scenes, paths, strict=True):
            info_card(ax, scene, path)

        traces = [Line2D([], [], color=METHODS[method][1], ls=style, lw=width, label=name)
                  for method, (name, _, style, width) in TRACE_STYLE.items()]
        traces.insert(0, traces.pop())
        fig.legend(handles=traces, frameon=False, loc="lower left", bbox_to_anchor=(.073, .066),
                   ncol=3, columnspacing=2.55, fontsize=9.4)
        landmarks = [
            Patch(facecolor=NODATA, label="Unobserved"),
            Patch(facecolor=TRUNK_COLOR, label="Observed tree trunks"),
            Patch(facecolor=BOX_COLOR, label="Added obstacles"),
            Line2D([], [], color=BOUNDARY_COLOR, lw=.8, label="Visible free-space boundary"),
            Line2D([], [], color=INK, marker="o", linestyle="none", label="Start"),
            Line2D([], [], color=INK, marker="*", linestyle="none", label="Goal"),
        ]
        fig.legend(handles=landmarks, frameon=False, loc="lower left", bbox_to_anchor=(.073, .044),
                   ncol=6, columnspacing=1.55, fontsize=8.6)
        fig.text(.08, .030, "κ = peak curvature (m⁻¹)   ·   S = minimum 3D stability margin (m)"
                 "   ·   Gate rej. = DDIM returned no trajectory",
                 color=SECONDARY, fontsize=8.8)
        fig.savefig(HERE / "qualitative_4scenes_all_baselines.png", dpi=DPI)
        plt.close(fig)


def main():
    plot_pareto(*collect_results())
    saved = VALIDATION.read(WORK / "replays.json")
    if ((saved["split"], saved["mode"], saved["seed"]) != ("val", MODE, VALIDATION.SEED)
            or tuple(map(VALIDATION.key, saved["scenes"])) != SCENES):
        raise ValueError("Expected four audited dynamic_partial replays in scene order")
    plot_qualitative(saved["scenes"])


if __name__ == "__main__":
    main()
