"""Render the validation latency trade-off and four paired trajectory examples."""

from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np

from simulation.benchmarks.val_stage2_ablation.comparison.evaluate import PMF_CPU, WORK, constrain_threads
from simulation.benchmarks.val_stage2_ablation.comparison.summarize import (
    ABA, BASE, CURV, HERE, MODE_LABELS, MODES, NEW, VALIDATION, STRICT, load_pmf, write_json,
)

INK = "#1c3040"
BASELINE_COLOR = "#794ccd"
HYBRID_COLOR = "#007f82"
BOX_COLOR = "#e88138"
NODATA = "#e7eaed"
FIGURE_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.edgecolor": "#b8c5ce",
    "xtick.color": INK, "ytick.color": INK,
}
DPI = 180

# Families share color. Different markers identify the sampling arm or post-processing.
METHOD_MARKS = (
    ("#627489", "D"), ("#4768ab", "s"), ("#4768ab", "P"),
    ("#d67125", "o"), ("#d67125", "s"), ("#d67125", "^"), ("#d67125", "D"),
    ("#b84f6c", "o"), ("#b84f6c", "D"),
    (BASELINE_COLOR, "o"), (BASELINE_COLOR, "D"),
    ("#64822b", "P"), ("#64822b", "D"),
    (HYBRID_COLOR, "o"), (HYBRID_COLOR, "*"),
    ("#858b91", "h"), ("#5b5144", "x"), ("#5b5144", "s"), ("#627489", "x"),
)
ABLATION_COLORS = {
    "Baseline": BASELINE_COLOR, "CF-Only": "#986859", "CurvMargin-Only": "#64822b",
    "Full": "#242975", "Hybrid": HYBRID_COLOR,
}


def plot_pareto(data):
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(15, 7.8), sharex=True, sharey=True)
        fig.subplots_adjust(left=.075, right=.98, top=.83, bottom=.32, wspace=.1)
        fig.text(.075, .949, "Latency vs strict feasibility", fontsize=25, fontweight="bold")
        fig.text(.075, .9, "Development set  /  Strict 1.6 across the static and dynamic observation modes",
                 fontsize=11, color="#506578")
        handles = []
        direct_names = [p["name"] for p in data[MODES[0]] if "ablation_family" not in p]
        marks = dict(zip(direct_names, METHOD_MARKS, strict=True))
        for ax, mode in zip(axes, MODES, strict=True):
            points = data[mode]
            front = sorted((p for p in points if p["pareto"]), key=lambda point: point["query_ms"])
            if front:
                ax.plot([p["query_ms"] for p in front], [p["strict_pct"] for p in front],
                        color="#8297a6", linestyle=":", linewidth=1.4, zorder=1)
            for entry in points:
                name = entry["name"]
                if "ablation_family" in entry:
                    color = ABLATION_COLORS[entry["ablation_family"]]
                    marker = "." if entry["sampling"] == "K=1" else "d"
                    ax.plot(entry["query_ms"], entry["strict_pct"], linestyle="none", marker=marker,
                            color=color, markersize=4.3 if entry["pareto"] else 3.5,
                            alpha=1 if entry["pareto"] else .55, zorder=5 if entry["pareto"] else 2)
                    if name == "Path MeanFlow Full step_15000 K=1":
                        ax.annotate(f'Full step_15000 K=1 · {entry["strict_pct"]:.1f}%',
                                    (entry["query_ms"], entry["strict_pct"]), xytext=(13, 12),
                                    textcoords="offset points", color=color, fontsize=8.5, va="center",
                                    arrowprops=dict(arrowstyle="-", color=color, lw=.8, shrinkB=3))
                    continue
                color, mark = marks[name]
                small_reference = entry["n"] < 1000
                face = "none" if small_reference else color
                highlight = NEW in name and "Gate@16" in name
                marker_size = 13 if highlight else 8 if CURV in name and "K=1" in name else 6.5
                ax.plot(entry["query_ms"], entry["strict_pct"], linestyle="none", marker=mark,
                        color=color, markerfacecolor=face, markeredgewidth=1.45 if small_reference else .9,
                        markersize=marker_size, zorder=8 if highlight else 4, clip_on=False)
                if mode == MODES[0]:
                    short_name = name.removeprefix("Path MeanFlow ")
                    handles.append(Line2D([], [], label=short_name, linestyle="none", marker=mark,
                                          color=color, markerfacecolor=face, markersize=8 if highlight else 6))
                if entry["n"] == 1000 and ((highlight or CURV in name) and "Gate@16" in name):
                    # Opposite offsets keep the two closely spaced leading points legible.
                    offset = (13, -16) if highlight and mode == MODES[0] else (13, 12)
                    if not highlight and mode == MODES[1]:
                        offset = (13, -15)
                    label = "Hybrid step_15000" if highlight else "CurvMargin-Only step_12500"
                    ax.annotate(f'{label} · {entry["strict_pct"]:.1f}%', (entry["query_ms"], entry["strict_pct"]),
                                xytext=offset, textcoords="offset points", color=color, fontsize=9.5,
                                weight="bold" if highlight else "normal", va="center",
                                arrowprops=dict(arrowstyle="-", color=color, lw=.8, shrinkB=5))
            ax.set_xscale("log")
            ax.set_xticks([6, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.set_xlim(5.9, 13200)
            ax.set_ylim(-3, 70)
            ax.set_title(MODE_LABELS[mode], loc="left", pad=10, fontweight="bold")
            ax.set_xlabel("Mean query latency (ms, log scale)", labelpad=9)
            ax.grid(True, which="major", color="#e4e9ed", zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Strict 1.6 passed (%)")
        handles.extend(Line2D([], [], marker="d", linestyle="none", color=color, markersize=4,
                              label=f"Other {family} snapshots") for family, color in ABLATION_COLORS.items())
        handles.append(Line2D([], [], color="#8297a6", linestyle=":", label="1,000-task Pareto frontier"))
        fig.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(.067, .065),
                   ncol=5, columnspacing=1.15, handletextpad=.5, labelspacing=.7, fontsize=8.6)
        fig.text(.075, .043,
                 "RTX 2060 for neural generators. CPU for A* and native planners. "
                 "CPU latency uses the 经典基线 20-task reference.",
                 color="#506578", fontsize=9)
        fig.text(.075, .018, "Filled: 1,000-task quality   •   Outline / ×: smaller quality reference"
                 "   •   Small dot / diamond: other K=1 / Gate@16 snapshots",
                 color="#506578", fontsize=9)
        fig.savefig(HERE / "pareto_latency_vs_strict16.png", dpi=DPI, facecolor="white")
        plt.close(fig)


def replay_case(tag, mode, key, count, records):
    before, after = ({VALIDATION.key(row): row for row in records[mode, name, count]}[key] for name in (BASE, NEW))
    if before[STRICT] or not after[STRICT]:
        raise ValueError(f"Expected a Strict recovery for {key}, {mode}")
    task = VALIDATION.task_for(key, mode)
    baseline = VALIDATION.query(task, BASE, count, ABA.CHECKPOINTS)
    hybrid = VALIDATION.query(task, NEW, count, PMF_CPU)
    rejected = baseline["failure_reason"] == "visible_gate_rejected"
    if rejected:
        baseline, gate_failures = VALIDATION.rejected_probe(task, "frozen")
    else:
        gate_failures = []
    audits = []
    for plan, cached in ((baseline, before), (hybrid, after)):
        audit = VALIDATION.score_plan(VALIDATION.METHODS[count], task, plan, 0.0, mode)
        if cached["found"] and any(audit[k] != cached[k] for k in (STRICT, "clear_ok", "stab_ok", "forb_ok")):
            raise ValueError(f"Replay changed the audit for {key}, {mode}")
        if cached["found"] and not np.isclose(audit["peak_curvature"], cached["peak_curvature"], atol=1e-4):
            raise ValueError(f"Replay changed the peak curvature for {key}, {mode}")
        audits.append({k: audit[k] for k in ("min_stability_margin", "peak_curvature", "clear_ok", "stab_ok",
                                               "forb_ok", "curv_1p6_ok", STRICT)})

    terrain = VALIDATION.load_environment(VALIDATION.DATA / "val" / key[0])
    static = task.visible_obstacle_mask & (np.asarray(terrain["obstacle_mask"]) > .5)
    extra = task.visible_obstacle_mask & ~static
    recovery = dict(environment=key[0], path_id=key[1], mode=mode, sampling=VALIDATION.MODE_LABELS[count],
                    title=tag, baseline_released=before["found"], gate_failures=gate_failures,
                    baseline_strict=before[STRICT], hybrid_strict=after[STRICT],
                    baseline_displayed_audit=audits[0], hybrid_displayed_audit=audits[1])
    return recovery, task, terrain, static, extra, baseline["path"], hybrid["path"]


def crosses_obstacle(path, obstacle):
    config = VALIDATION.MAP_CONFIG
    cells, _ = VALIDATION.polyline_cells(path[:, :2], obstacle.shape, config.bounds, config.resolution)
    return bool((VALIDATION.erode_mask_for_vehicle(~obstacle)[cells] < .5).any())


def select_cases(records):
    static = MODES[0]
    dynamic = MODES[1]
    chosen = [
        replay_case("Near the curvature limit", static, ("env000001", 3), 1, records),
        replay_case("Curvature margin restored", static, ("env000013", 0), 1, records),
    ]
    for before, after in zip(records[dynamic, BASE, 16], records[dynamic, NEW, 16], strict=True):
        if (before.get("failure_reason") != "visible_gate_rejected" or not after[STRICT]
                or before["observation"]["extra_obstacle_count"] < 3):
            continue
        key = VALIDATION.key(before)
        if any(case[0]["environment"] == key[0] for case in chosen):
            continue
        case = replay_case("Detour around added obstacles", dynamic, key, 16, records)
        summary, _, _, _, extra, old_path, new_path = case
        if (not summary["baseline_displayed_audit"]["clear_ok"] and crosses_obstacle(old_path, extra)
                and not crosses_obstacle(new_path, extra)):
            chosen.append(case)
            if len(chosen) == 4:
                return chosen
    raise ValueError("Expected two distinct dynamic obstacle recoveries")


def overlay(ax, mask, extent, color, alpha):
    rgba = np.zeros((*mask.shape, 4))
    rgba[mask, :3] = to_rgb(color)
    rgba[mask, 3] = alpha
    ax.imshow(rgba, origin="lower", extent=extent, interpolation="nearest")


def plot_case(ax, case, index):
    meta, task, terrain, static, extra, baseline, hybrid_path = case
    extent = terrain["bounds"]
    ax.imshow(terrain["elevation"], origin="lower", extent=extent, cmap="gist_earth",
              interpolation="bilinear", alpha=.72)
    overlay(ax, ~task.observed_mask, extent, NODATA, .88)
    overlay(ax, static, extent, "#303b43", .85)
    overlay(ax, extra, extent, BOX_COLOR, .97)
    if task.mask.min() < .5 < task.mask.max():
        ax.contour(task.mask, origin="lower", extent=extent, levels=[.5],
                   linewidths=.45, colors=["#456b77"], alpha=.65)
    for path, color, style in ((hybrid_path, HYBRID_COLOR, "-"),
                               (baseline, BASELINE_COLOR, "-" if meta["baseline_released"] else "--")):
        line, = ax.plot(path[:, 0], path[:, 1], linestyle=style, color=color, lw=2.3, zorder=5)
        line.set_path_effects([patheffects.Stroke(linewidth=3.8, foreground="#fff"), patheffects.Normal()])
    ax.scatter(*task.start[:2], s=44, marker="o", color=INK, edgecolors="white", zorder=6)
    ax.scatter(*task.goal[:2], s=87, marker="*", color=INK, edgecolors="white", zorder=6)

    def caption(name, row):
        clear = "pass" if row["clear_ok"] else "fail"
        return (f'{name}    peak κ {row["peak_curvature"]:.3f} m⁻¹'
                f'    Stab {row["min_stability_margin"]:+.3f} m    Clear {clear}')

    ax.text(.03, .03, "\n".join((caption("Baseline", meta["baseline_displayed_audit"]),
                                 caption("Hybrid", meta["hybrid_displayed_audit"]))),
            transform=ax.transAxes, color=INK, va="bottom", fontsize=8.5, zorder=7,
            bbox=dict(facecolor="white", alpha=.94, edgecolor="none", boxstyle="round,pad=.45"))
    mode = MODE_LABELS[meta["mode"]].split()[0]
    ax.set_title(f'{index}  {mode} · {meta["title"]}\n'
                 f'{meta["environment"]} / path_{meta["path_id"]} · {meta["sampling"]}',
                 loc="left", fontsize=11.5, fontweight="bold", pad=9)
    ax.set_xticks(np.arange(-10, 11, 5))
    ax.set_yticks(np.arange(-10, 11, 5))
    ax.set_xlabel("World x (m)")
    ax.set_ylabel("World y (m)")


def plot_qualitative():
    constrain_threads()
    records = load_pmf(ABA.task_keys()["full"], "full")
    cases = select_cases(records)
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12, 13.2))
        fig.subplots_adjust(left=.08, right=.96, bottom=.11, top=.86, wspace=.27, hspace=.37)
        fig.text(.08, .963, "Four paired Strict 1.6 recoveries", fontsize=24, fontweight="bold")
        fig.text(.08, .927, "Baseline step_10000 and Hybrid step_15000 on the same development requests",
                 fontsize=11, color="#506578")
        for i, (ax, case) in enumerate(zip(axes.flat, cases, strict=True), start=1):
            plot_case(ax, case, i)
        handles = [
            Line2D([], [], color=BASELINE_COLOR, lw=2.4, label="Baseline step_10000"),
            Line2D([], [], color=HYBRID_COLOR, lw=2.4, label="Hybrid step_15000"),
            Line2D([], [], color=BASELINE_COLOR, lw=2.4, ls="--", label="Top rejected Gate proposal"),
            Patch(facecolor=NODATA, label="Unobserved"),
            Patch(facecolor="#303b43", label="Observed obstacles"),
            Patch(facecolor=BOX_COLOR, label="Added dynamic obstacles"),
            Line2D([], [], color="#456b77", lw=.8, label="Visible free-space boundary"),
            Line2D([], [], color=INK, marker="o", linestyle="none", label="Start"),
            Line2D([], [], color=INK, marker="*", linestyle="none", label="Goal"),
        ]
        fig.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(.08, .028),
                   ncol=3, columnspacing=1.85, labelspacing=.62, fontsize=9.2)
        fig.savefig(HERE / "qualitative_baseline_vs_hybrid.png", dpi=DPI, facecolor="white")
        plt.close(fig)
    write_json(WORK / "qualitative_cases.json", [case[0] for case in cases], indent=2)


if __name__ == "__main__":
    plot_qualitative()
