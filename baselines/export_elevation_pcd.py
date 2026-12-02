"""Write a dataset elevation grid as an ASCII PCD for external planners."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from baselines.common import grid_to_world, load_environment
from path_meanflow.config import MAP_RESOLUTION


def elevation_to_xyz(
    elevation: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    elevation = np.asarray(elevation)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != elevation.shape:
            raise ValueError(
                f"mask shape {mask.shape} does not match elevation {elevation.shape}"
            )
    height, width = elevation.shape
    points = []
    for row in range(height):
        for col in range(width):
            if mask is not None and float(mask[row, col]) < 0.5:
                continue
            z = float(elevation[row, col])
            if not np.isfinite(z):
                continue
            x, y = grid_to_world(row, col)
            points.append((x, y, z))
    return np.asarray(points, dtype=np.float64)


def elevation_to_dense_xyz(
    elevation: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    point_spacing: float = 0.05,
) -> np.ndarray:
    """Bilinearly sample terrain while requiring observed interpolation support."""
    elevation = np.asarray(elevation, dtype=np.float64)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != elevation.shape:
            raise ValueError(
                f"mask shape {mask.shape} does not match elevation {elevation.shape}"
            )
    subdivisions = int(round(float(MAP_RESOLUTION) / float(point_spacing)))
    if subdivisions < 1 or not np.isclose(
        subdivisions * float(point_spacing), float(MAP_RESOLUTION)
    ):
        raise ValueError("point_spacing must evenly divide the terrain resolution")
    origin_x, origin_y = grid_to_world(0, 0)
    source_x = origin_x + np.arange(elevation.shape[1]) * float(MAP_RESOLUTION)
    source_y = origin_y + np.arange(elevation.shape[0]) * float(MAP_RESOLUTION)
    target_x = (
        origin_x
        - 0.5 * float(MAP_RESOLUTION)
        + (np.arange(elevation.shape[1] * subdivisions) + 0.5)
        * float(point_spacing)
    )
    target_y = (
        origin_y
        - 0.5 * float(MAP_RESOLUTION)
        + (np.arange(elevation.shape[0] * subdivisions) + 0.5)
        * float(point_spacing)
    )
    horizontal = np.stack(
        [np.interp(target_x, source_x, row) for row in elevation],
        axis=0,
    )
    dense = np.stack(
        [np.interp(target_y, source_y, horizontal[:, col]) for col in range(horizontal.shape[1])],
        axis=1,
    )
    observed = np.isfinite(dense)
    if mask is not None:
        source_observed = np.asarray(mask, dtype=np.float32) >= 0.5
        right = np.searchsorted(source_x, target_x)
        left = np.clip(right - 1, 0, len(source_x) - 1)
        right = np.clip(right, 0, len(source_x) - 1)
        lower = np.searchsorted(source_y, target_y) - 1
        upper = np.clip(lower + 1, 0, len(source_y) - 1)
        lower = np.clip(lower, 0, len(source_y) - 1)
        observed &= (
            source_observed[np.ix_(lower, left)]
            & source_observed[np.ix_(lower, right)]
            & source_observed[np.ix_(upper, left)]
            & source_observed[np.ix_(upper, right)]
        )
    x_grid, y_grid = np.meshgrid(target_x, target_y)
    return np.stack(
        [x_grid[observed], y_grid[observed], dense[observed]],
        axis=1,
    ).astype(np.float64)


def write_pcd(path: Path, points: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {len(points)}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {len(points)}\n"
        "DATA ascii\n"
    )
    with open(path, "w") as handle:
        handle.write(header)
        for x, y, z in points:
            handle.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    env = load_environment(Path(args.env_dir))
    points = elevation_to_xyz(env["elevation"])
    write_pcd(Path(args.output), points)
    print(f"wrote {args.output} with {len(points)} points")


if __name__ == "__main__":
    main()
