"""Plot the CA20 footprint, split distributions and nine held-out scenes."""

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
import numpy as np

from apps.data_tools.build_ca20_test_dataset import (
    BOUNDS, DEV, DIAGNOSTICS, PATHS, read_json, read_pickle, slope_degrees,
)


def plot_spatial(manifest, output):
    origin = np.asarray(manifest["site_origin_xy"])
    excluded = np.asarray(manifest["geographic_provenance"]["historical_val_map_043"]["center_xy"]) - origin
    corners = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]])
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    ax.set_facecolor("#f4f7f2")
    for index, item in enumerate(manifest["environments"].values()):
        angle = math.radians(item["yaw_deg"])
        c, s = math.cos(angle), math.sin(angle)
        center = np.asarray(item["center_xy"]) - origin
        patch = Polygon(corners @ np.array([[c, s], [-s, c]]) + center,
                        facecolor="#329077", edgecolor="#155642", linewidth=.7, alpha=.75,
                        label="CA20 test crops (100)" if index == 0 else None)
        ax.add_patch(patch)
    ax.add_patch(Circle(excluded, 60, color="#b42332", fill=False, linestyle="--", linewidth=1.5,
                        label="60 m center exclusion"))
    ax.scatter(*excluded, color="#b42332", marker="*", s=115, zorder=3, label="Historical CA20 val/map_043")
    ax.set(xlim=(0, 1000), ylim=(0, 1000), aspect="equal",
           xlabel="Easting from tile origin (m)", ylabel="Northing from tile origin (m)",
           title="CA20 Graup holdout crop locations")
    ax.legend(loc="upper right", framealpha=.95)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def split_metrics(directory):
    metrics = {key: [] for key in ("obstacle", "median", "p95", "relief", "length")}
    for environment in sorted(directory.glob("env*")):
        terrain = read_pickle(environment / "map.p")
        tensor = terrain["tensor"]
        slope = slope_degrees(tensor[..., 1:])
        metrics["obstacle"].append(100 * float(terrain["obstacle_segmentation"]["obstacle_fraction"]))
        metrics["median"].append(float(np.median(slope)))
        metrics["p95"].append(float(np.quantile(slope, .95)))
        metrics["relief"].append(float(np.diff(np.quantile(tensor[..., 0], [.01, .99]))[0]))
        for path_file in sorted(environment.glob("path_*.p")):
            path = read_pickle(path_file)["path"][:, :2]
            metrics["length"].append(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()))
    return metrics


def plot_distributions(root, output):
    splits = [split_metrics(path) for path in (DEV / "train", DEV / "val", root / "test")]
    labels = ["Train\nWA21", "Val\n99 AZ17 + 1 WA21", "Test\nCA20"]
    palettes = ["#668cad", "#b37b4e", "#39927b"]
    metrics = [
        ("obstacle", "Obstacle cells (%)"), ("median", "Median slope (°)"),
        ("p95", "95th-percentile slope (°)"), ("relief", "Elevation relief, P99 − P1 (m)"),
        ("length", "Reference path length (m)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax, (key, title) in zip(axes.flat, metrics):
        boxes = ax.boxplot([split[key] for split in splits], patch_artist=True, showfliers=True,
                           medianprops={"color": "#17313c", "linewidth": 1.6},
                           flierprops={"marker": ".", "markersize": 3, "alpha": .35})
        for box, color in zip(boxes["boxes"], palettes):
            box.set_facecolor(color)
            box.set_alpha(.68)
        ax.set_xticks(range(1, 4), labels, fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.22)
    axes.flat[-1].axis("off")
    counts = " / ".join(f"{len(split['length']):,}" for split in splits)
    axes.flat[-1].text(.06, .52,
                      "100 maps per split\n"
                      f"Path totals: {counts}\n"
                      "Slope uses the saved terrain normals.",
                      transform=axes.flat[-1].transAxes, va="center")
    fig.savefig(output, dpi=175)
    plt.close(fig)
    return {
        name: {
            "environment_count": len(split["obstacle"]), "path_count": len(split["length"]),
            "quantiles": {key: dict(zip(("p05", "median", "p95"), np.quantile(values, (.05, .5, .95)).tolist()))
                          for key, values in split.items()},
        }
        for name, split in zip(("train", "val", "test"), splits)
    }


def plot_gallery(root, output):
    # Show the same 9 uniformly spaced indices regardless of path shape.
    indices = range(0, 89, 11)
    fig, axes = plt.subplots(3, 3, figsize=(12, 12), layout="constrained")
    xmin, xmax, ymin, ymax = BOUNDS
    coordinates = np.linspace(-9.9, 9.9, 100)
    for ax, index in zip(axes.flat, indices):
        env = root / "test" / f"env{index:06d}"
        terrain = read_pickle(env / "map.p")
        tensor = terrain["tensor"]
        elevation = tensor[..., 0]
        slope = slope_degrees(tensor[..., 1:])
        occupied = np.ma.masked_where(terrain["obstacle_mask"] == 0, terrain["obstacle_mask"])
        slope_plot = ax.imshow(slope, origin="lower", extent=BOUNDS, vmin=0, vmax=65, cmap="Greys")
        ax.contour(coordinates, coordinates, elevation, levels=7, linewidths=.45, colors=["#448076"], alpha=.75)
        ax.imshow(occupied, origin="lower", extent=BOUNDS, vmin=0, vmax=1,
                  cmap=ListedColormap(["#d9583b"]), interpolation="nearest", alpha=.7)
        for task in range(PATHS):
            path = read_pickle(env / f"path_{task}.p")["path"]
            ax.plot(*path[:, :2].T, color="#225ca5", linewidth=.75, alpha=.7)
            ax.scatter(*path[0, :2], s=10, color="#087754", edgecolors="white", linewidths=.25, zorder=4)
            ax.scatter(*path[-1, :2], s=13, color="#183752", marker="x", linewidths=.75, zorder=4)
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal",
               xticks=(-10, 0, 10), yticks=(-10, 0, 10), title=env.name)
        ax.tick_params(labelsize=8)
    legend = [
        Line2D([], [], color="#448076", linewidth=1, label="Elevation contour"),
        Line2D([], [], color="#d9583b", marker="s", linestyle="", label="pcseg obstacle"),
        Line2D([], [], color="#225ca5", label="Reference trajectory"),
        Line2D([], [], color="#087754", marker="o", linestyle="", label="Start"),
        Line2D([], [], color="#183752", marker="x", linestyle="", label="Goal"),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncol=5, frameon=False)
    fig.colorbar(slope_plot, ax=axes, shrink=.72, label="Slope (°)")
    fig.savefig(output, dpi=175)
    plt.close(fig)


def plot_diagnostics(root):
    from apps.data_tools.build_ca20_test_dataset import write_json

    DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
    plot_spatial(read_json(root / "test_ca20_manifest.json"), DIAGNOSTICS / "ca20_spatial_layout.png")
    comparisons = plot_distributions(root, DIAGNOSTICS / "split_distribution_compare.png")
    write_json(DIAGNOSTICS / "split_distribution_metrics.json", comparisons)
    plot_gallery(root, DIAGNOSTICS / "ca20_samples_gallery.png")
