"""Render the CA20 latency plot and audited trajectory overlays from saved results."""


from .evaluate import ASTAR, CFM, DDIM, DET, HERE, OURS, STRICT, THYBRID, UNEVEN, task_for

from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np

from simulation.benchmarks.val_paper_figures.figures import (
    BOUNDARY_COLOR, BOX_COLOR, DPI, FIGURE_STYLE, HYBRID_COLOR, INK, NODATA, SECONDARY, TRUNK_COLOR,
    METHODS as DEVELOPMENT_STYLE, overlay,
)
from .summarize import METHODS

FIGURES = ("ca20_pareto_7methods.png", "ca20_4scenes_all_baselines.png")
STYLE = DEVELOPMENT_STYLE | {OURS: ("Hybrid 15000 updates", HYBRID_COLOR, "*")}
SHORT = {
    OURS: "Path MeanFlow Hybrid 15000 updates",
    DDIM: "Spline-DDIM + Guidance",
    CFM: "CFM-ODE",
    DET: "Det. Spline + S2",
    ASTAR: "Neural A* + Spline Fit",
    UNEVEN: "Uneven Planner (1.6)",
    THYBRID: "T-Hybrid A* + Smooth",
}
PLOT_METHODS = (OURS, THYBRID, UNEVEN, ASTAR, DET, DDIM)
TRACE_WIDTH = {OURS: 2.8, THYBRID: 1.9, UNEVEN: 1.8, ASTAR: 1.8, DET: 1.7, DDIM: 1.8}
TRACE_LINE = {OURS: "-", THYBRID: "-", UNEVEN: "-", ASTAR: "-.", DET: "--", DDIM: ":"}


def plot_pareto(data):
    def coordinates(row, method):
        timing = data["cpu_timing_20"][ASTAR] if method == ASTAR else row
        return timing["query_time_ms"]["mean"], 100 * row["counts"][STRICT] / row["n"]

    full = {method: coordinates(row, method) for method, row in data["table_iii_b"].items()}
    paired = {method: coordinates(row, method) for method, row in data["table_iii_a"].items()}
    full["k1"] = coordinates(data["proposal_budget"]["1"]["cuda"], OURS)
    paired["k1"] = coordinates(data["test_b_paired_hybrid"]["1"], OURS)
    names = {OURS: "Hybrid 15000 updates · Gate@16", "k1": "Hybrid 15000 updates · K=1"}
    names.update({method: SHORT[method] for method in METHODS if method != OURS})
    marks = STYLE | {"k1": ("Hybrid 15000 updates · K=1", STYLE[OURS][1], "o")}

    with plt.rc_context(FIGURE_STYLE):
        fig = plt.figure(figsize=(13.8, 7.15), facecolor="white")
        ax = fig.add_axes((.079, .16, .545, .665))
        fig.text(.079, .926, "Latency vs Strict 1.6", fontsize=25, weight="bold")
        fig.text(.079, .872, "CA20 Test-B · Held-out California forest · Partial survey with added obstacles",
                 color=SECONDARY, fontsize=12)

        def frontier(points, linestyle):
            nondominated = sorted({(x, y) for x, y in points.values()
                                   if not any(a <= x and b >= y and (a, b) != (x, y)
                                              for a, b in points.values())})
            if len(nondominated) > 1:
                ax.plot(*zip(*nondominated), linestyle=linestyle, lw=1.25, color="#8999a5", zorder=1)

        frontier(full, "--")
        frontier(paired, ":")
        for method in names:
            _, color, marker = marks[method]
            size = 14 if method == OURS else 9
            if method in full:
                ax.plot(*full[method], marker=marker, ls="none", color=color, markersize=size, zorder=4)
            ax.plot(*paired[method], color=color, marker=marker, ls="none", markerfacecolor="none",
                    markeredgewidth=1.65, markersize=size + 3, zorder=5)
        ax.set(xscale="log", xlabel="Mean planning query (ms, log scale)", ylabel="Strict 1.6 pass rate (%)")
        ax.set_xticks((10, 20, 50, 100, 200, 500))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:,.0f}"))
        ax.grid(True, which="major", color="#e6ebef", linewidth=.8)
        ax.set_ylim(bottom=-max(1.4, ax.get_ylim()[1] * .035))
        ax.set_axisbelow(True)
        handles = [
            Line2D([], [], color="#8999a5", marker="o", ls="--", markerfacecolor=INK,
                   markeredgecolor=INK, label="1,000 tasks"),
            Line2D([], [], color="#8999a5", marker="o", ls=":", markerfacecolor="none", markeredgecolor=INK,
                   label="100 matched terrains"),
        ]
        ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=9)

        legend = fig.add_axes((.645, .23, .355, .59))
        legend.set(xlim=(0, 1), ylim=(0, 1))
        legend.set_axis_off()
        legend.text(.02, 1.035, "STRICT 1.6 PASS RATE", fontsize=9.7, weight="bold", color=SECONDARY)
        legend.text(.735, .95, "1,000", fontsize=9.3, ha="right", color=SECONDARY)
        legend.text(.925, .95, "100 paired", fontsize=9.3, ha="right", color=SECONDARY)
        for i, (method, name) in enumerate(names.items()):
            y = .85 - .092 * i
            _, color, marker = marks[method]
            legend.plot(.025, y, marker=marker, color=color, ls="none", markersize=8,
                        transform=legend.transAxes, clip_on=False)
            legend.text(.063, y, name, color=color, fontsize=9.5, va="center")
            legend.text(.735, y, f"{full[method][1]:.1f}%" if method in full else "—",
                        ha="right", va="center", fontsize=9.5, color=INK)
            legend.text(.925, y, f"{paired[method][1]:.1f}%", ha="right", va="center",
                        fontsize=9.5, color=INK)
        uneven = data["table_iii_a"][UNEVEN]
        setup = uneven["setup_time_ms"]
        if setup["mean"] is not None:
            legend.text(.063, .084, f"Uneven map setup  +{setup['mean']/1000:.1f} s "
                        f"(n={setup['n']})", fontsize=9.5, color=STYLE[UNEVEN][1])
        fig.text(.079, .057, "PMF, DDIM, CFM and Det. Spline on RTX 2060. Neural A* latency from 20 "
                 "single-thread CPU requests. Native planners on CPU, 4 shards.",
                 fontsize=8.9, color=SECONDARY)
        fig.savefig(HERE / FIGURES[0], dpi=DPI)
        plt.close(fig)


def status(row):
    if not row["found"]:
        return {"visible_gate_rejected": "Gate rejected", "timeout": "Timeout"}.get(
            row["failure_reason"], "No path")
    if row[STRICT]:
        return "Pass"
    failed = [name for field, name in (("clear_ok", "Collision"), ("forb_ok", "Visible"),
                                      ("stab_ok", "Stability"), ("curv_1p6_ok", "Curvature"),
                                      ("yaw_ok", "Pose")) if not row[field]]
    if "Collision" in failed and "Visible" in failed:
        failed.remove("Visible")
    return " + ".join(failed) or "Invalid"


def plot_scene(ax, card, key, methods, scene_index):
    task, terrain, observation = task_for(key, "Test-B")
    static = terrain.pcseg & task.observed_mask
    extra = observation.auto_extra_world
    ax.imshow(terrain.elevation, origin="lower", extent=(-10, 10, -10, 10), cmap="gist_earth",
              interpolation="bilinear", alpha=.72)
    extent = (-10, 10, -10, 10)
    overlay(ax, ~task.observed_mask, extent, NODATA, .90)
    overlay(ax, static, extent, TRUNK_COLOR, .88)
    overlay(ax, extra, extent, BOX_COLOR, .96)
    if task.mask.any() and not task.mask.all():
        ax.contour(task.mask, origin="lower", extent=extent, levels=[.5],
                   linewidths=.47, colors=[BOUNDARY_COLOR], alpha=.72)

    for zorder, method in enumerate(reversed(PLOT_METHODS), start=5):
        row = methods[method]
        if not row["found"]:
            continue
        xy = np.asarray(row["xy"])
        width = TRACE_WIDTH[method]
        line, = ax.plot(*xy.T, linestyle=TRACE_LINE[method], color=STYLE[method][1],
                        lw=width, zorder=zorder, alpha=.95)
        line.set_path_effects([patheffects.Stroke(linewidth=width + .75, foreground="white"),
                               patheffects.Normal()])
    ax.scatter(*task.start[:2], s=39, marker="o", color=INK, edgecolors="white", zorder=20)
    ax.scatter(*task.goal[:2], s=88, marker="*", color=INK, edgecolors="white", zorder=20)
    ax.set_title(f"({chr(97 + scene_index)})  {key[0]} / path_{key[1]}", loc="left", fontsize=11.5,
                 fontweight="bold", pad=8)
    ax.set(xlim=(-10, 10), ylim=(-10, 10), xlabel="World x (m)", ylabel="World y (m)",
           xticks=np.arange(-10, 11, 5), yticks=np.arange(-10, 11, 5), aspect="equal")

    card.set_axis_off()
    card.add_patch(plt.Rectangle((.00, .015), 1, .975, transform=card.transAxes,
                                 facecolor="#f2f5f7", edgecolor="none"))
    for x, label, ha in ((.035, "METHOD", "left"), (.315, "STRICT AUDIT", "left"),
                         (.80, "κ (m⁻¹)", "right"), (.965, "S (m)", "right")):
        card.text(x, .875, label, ha=ha, va="center", color=SECONDARY, fontsize=7.7, weight="bold")
    names = ("Ours", "T-Hybrid", "Uneven", "Neural A*", "Det. S2", "DDIM")
    for index, (method, label) in enumerate(zip(PLOT_METHODS, names, strict=True)):
        row = methods[method]
        y = .74 - .113 * index
        if row["found"]:
            curvature = f"{row['peak_curvature']:.2f}"
            margin = f"{row['min_stability_margin']:+.2f}"
        else:
            curvature = margin = "—"
        card.text(.035, y, label, va="center", fontsize=8.1, color=STYLE[method][1], weight="bold")
        card.text(.315, y, status(row), va="center", fontsize=8.05, color=INK)
        card.text(.80, y, curvature, ha="right", va="center", fontsize=8.1, color=INK)
        card.text(.965, y, margin, ha="right", va="center", fontsize=8.1, color=INK)


def plot_scenes(scenes):
    with plt.rc_context(FIGURE_STYLE):
        fig = plt.figure(figsize=(12.7, 14.4), facecolor="white")
        grid = fig.add_gridspec(2, 2, left=.09, right=.95, bottom=.109, top=.887,
                                wspace=.22, hspace=.18)
        fig.text(.09, .955, "Planning trajectories across four CA20 terrains", fontsize=22, weight="bold")
        fig.text(.09, .920, "Test-B · Saved paths from the paired terrain subset",
                 fontsize=11, color=SECONDARY)
        for i, (key, methods) in enumerate(scenes.items()):
            sub = grid[i // 2, i % 2].subgridspec(2, 1, height_ratios=(4, 1.35), hspace=.22)
            plot_scene(fig.add_subplot(sub[0]), fig.add_subplot(sub[1]), key, methods, i)

        traces = [Line2D([], [], color=STYLE[method][1], ls=TRACE_LINE[method],
                         lw=TRACE_WIDTH[method], label=SHORT[method]) for method in PLOT_METHODS]
        fig.legend(handles=traces, frameon=False, loc="lower left", bbox_to_anchor=(.082, .038),
                   ncol=3, columnspacing=2.1, fontsize=9.2)
        landmarks = [
            Patch(facecolor=NODATA, label="Unobserved"),
            Patch(facecolor=TRUNK_COLOR, label="Observed trees"),
            Patch(facecolor=BOX_COLOR, label="Added obstacles"),
            Line2D([], [], color=BOUNDARY_COLOR, lw=.9, label="Visible boundary"),
            Line2D([], [], color=INK, marker="o", ls="none", label="Start"),
            Line2D([], [], color=INK, marker="*", ls="none", label="Goal"),
        ]
        fig.legend(handles=landmarks, frameon=False, loc="lower left", bbox_to_anchor=(.082, .017),
                   ncol=6, columnspacing=1.4, fontsize=8.7)
        fig.savefig(HERE / FIGURES[1], dpi=DPI)
        plt.close(fig)
