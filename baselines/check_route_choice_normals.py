"""Compare forest training inputs with the UGV deployment input before any network call."""

import argparse
import json
import pickle
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dataLoader_dit import UnevenPathDataLoader, compute_map_yaw_bins, compute_world_map_yaw_bins
from deployment.inference import PathMeanFlowPlanner, generate_path
from deployment.maps import terrain_from_grid_map
from dit.Models import PathMeanFlowTransformer
from map_config import MAP_CONFIG
from path_inputs import MASK_NOISE_SEED_OFFSET


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/forest_hab_15_9_9p1_yaw_v5_20261104"
CHECKPOINTS = {
    "stage1": ROOT / "data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105/stage1_best.pth",
    "stage2": ROOT / "data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106/stage2_best.pth",
}
SEED = 20260831
STORAGE_SIGN = np.array([-1., -1., 1.], dtype=np.float32)


def check_training_archive():
    # Pair all actual training map.p files with their own original NPZ sidecars.
    pairs = sorted((DATASET / "train").glob("env*/map.p"))
    worst_saved = np.zeros(4)
    worst_physical = 0.
    cells = 0
    for path in pairs:
        with path.open("rb") as f:
            archive = pickle.load(f)
        with np.load(Path(archive["external_map_path"]).with_suffix(".npz")) as source:
            elevation = source["elevation"]
            normals = np.stack([source["normal_" + a] for a in "xyz"], axis=-1)
            saved_expected = np.dstack([elevation, normals * STORAGE_SIGN])
            worst_saved = np.maximum(worst_saved, np.abs(saved_expected - archive["tensor"]).max(axis=(0, 1)))
            gy, gx = np.gradient(elevation.astype(float), float(source["resolution"]))
            physical = np.dstack([-gx, -gy, np.ones_like(gx)])
            physical /= np.linalg.norm(physical, axis=-1, keepdims=True)
            worst_physical = max(worst_physical, float(np.max(np.abs(normals - physical))))
        cells += elevation.size
    if not pairs:
        raise RuntimeError("No forest training archive pairs")
    return {"training_maps": len(pairs), "cells": cells, "max_abs_error_saved_at_same_row_col": worst_saved.tolist(),
            "max_abs_error_world_normal_from_elevation_gradient": worst_physical}


def known_message():
    # The producer's standard column-major matrix has row index increasing toward
    # -world x and column index toward -world y. Use explicit coordinate indices
    # (independent of the deployment map encoder) with a shifted circular buffer.
    axis = -MAP_CONFIG.half_extent + (np.arange(MAP_CONFIG.grid_size) + .5) * MAP_CONFIG.resolution
    x, y = np.meshgrid(axis, axis)
    height = .3*x - .4*y
    normal = np.asarray([-.3, .4, 1.0], dtype=np.float32)
    normal /= np.linalg.norm(normal)
    obstacle = (x < -3.7) & (x > -6.1) & (y > 1.5) & (y < 6.5)
    layers = {"elevation": height.astype(np.float32), **{
        "normal_"+a: np.full(x.shape, normal[i], dtype=np.float32) for i, a in enumerate("xyz")
    }, "obstacle_mask": obstacle.astype(np.float32)}
    n = len(axis)
    buf_y, buf_x = np.indices((n, n))
    start_x, start_y = 11, 17
    world_x = n-1 - ((buf_x-start_x) % n)
    world_y = n-1 - ((buf_y-start_y) % n)
    msg = SimpleNamespace(
        info=SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=0., y=0.),
                                                  orientation=SimpleNamespace(x=0., y=0., z=0., w=1.)),
                             resolution=MAP_CONFIG.resolution, length_x=20., length_y=20.,
                             header=SimpleNamespace(stamp=SimpleNamespace(to_sec=lambda: 3.), frame_id="map")),
        data=[], layers=list(layers), outer_start_index=start_x, inner_start_index=start_y)
    dims = [SimpleNamespace(label="column_index", size=n), SimpleNamespace(label="row_index", size=n)]
    for values in layers.values():
        msg.data.append(SimpleNamespace(layout=SimpleNamespace(dim=dims, data_offset=0),
                                        data=values[world_y, world_x].ravel()))
    return msg, axis, layers, normal


def training_input(root, layers, start, goal, *, demonstration=None):
    env = root / "env000000"
    env.mkdir()
    normals = np.stack([layers["normal_"+a] for a in "xyz"], axis=-1)
    tensor = np.dstack([layers["elevation"], normals * STORAGE_SIGN])
    with (env / "map.p").open("wb") as stream:
        pickle.dump({"tensor": tensor, "bounds": MAP_CONFIG.bounds, "resolution": MAP_CONFIG.resolution,
                     "mask": 1 - layers["obstacle_mask"]}, stream)
    if demonstration is None:
        demonstration = np.linspace(start, goal, num=22)
    with (env / "path_0.p").open("wb") as stream:
        pickle.dump({"path": np.asarray(demonstration, dtype=np.float32)}, stream)
    dataset = UnevenPathDataLoader(["env000000"], str(root), partial_observation=False, include_mask=True)
    return dataset.get_item(0, noise_seed=SEED + MASK_NOISE_SEED_OFFSET)["map"].numpy()


class InputCaptured(Exception):
    def __init__(self, tensor):
        super().__init__("stop before the neural network")
        self.tensor = tensor


class InputProbe:
    num_edges = PathMeanFlowTransformer.NUM_EDGES

    def __init__(self, scale):
        self.coordinate_scale = scale

    def sample(self, map_input, *args, **kwargs):
        raise InputCaptured(map_input.squeeze(0).numpy())


def capture(metadata, normals, mask, start, goal):
    try:
        generate_path(InputProbe(metadata["model_args"]["coordinate_scale"]), metadata, "cpu",
                      normals, mask, start, goal, seed=SEED)
    except InputCaptured as sample:
        return sample.tensor
    raise RuntimeError("Deployment call missed input capture")


def capture_world_input(metadata, terrain, start, goal):
    """Use the same crop and planner as a vehicle request, stopping at model.sample."""
    planner = PathMeanFlowPlanner.__new__(PathMeanFlowPlanner)
    planner.model = InputProbe(metadata["model_args"]["coordinate_scale"])
    planner.checkpoint, planner.device = metadata, torch.device("cpu")
    normals, mask = terrain.crop((start[:2] + goal[:2]) / 2)
    try:
        planner.plan(normals, mask, start, goal, seed=SEED)
    except InputCaptured as sample:
        return sample.tensor
    raise RuntimeError("Vehicle planner missed input capture")


def crop_for_forest_checkpoint(terrain, center):
    """Diagnostic only. Match legacy network channels using available measurements."""
    _, vehicle_mask = terrain.crop(center)
    obstacle = np.asarray(terrain.layers["obstacle_mask"])
    # Remove only the obstacle filter from the normal measurement calculation.
    # Any undefined measurement or unknown cell remains unusable. The original
    # vehicle mask is always passed into the network without modification.
    measured_layers = dict(terrain.layers, obstacle_mask=np.where(np.isfinite(obstacle), 0., np.nan))
    normals, _ = replace(terrain, layers=measured_layers).crop(center)
    return normals * STORAGE_SIGN, vehicle_mask


def comparison(actual, expected):
    err = np.abs(actual - expected)
    known = expected[3] > .5
    return {"visible_cells": int(known.sum()), "invisible_cells": int((~known).sum()),
            "visible_cells_abs_error_over_1e-5": int(np.sum(np.max(err[:3], axis=0)[known] > 1e-5)),
            "mask_different_cells": int(np.count_nonzero(err[3])),
            "visible_max_abs_error_xyz": err[:3,known].max(axis=1).tolist(),
            "invisible_max_abs_error_xyz": err[:3,~known].max(axis=1).tolist(),
            "max_abs_error_all": float(err.max())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    archive = check_training_archive()
    msg, axis, layers, normal = known_message()
    terrain = terrain_from_grid_map(msg)
    data_error = max(float(np.max(np.abs(v-terrain.layers[k]))) for k, v in layers.items())
    coords_error = float(max(np.max(np.abs(axis-terrain.x)), np.max(np.abs(axis-terrain.y))))
    adapted_normals, adapted_mask = crop_for_forest_checkpoint(terrain, (0., 0.))
    # A second case removes all five measurements in the same rectangle. Only
    # the offline training reference can see the complete plane behind this gap.
    missing = layers["obstacle_mask"] > .5
    incomplete_layers = {k: np.where(missing, np.nan, v) for k, v in terrain.layers.items()}
    incomplete = replace(terrain, layers=incomplete_layers)
    gap_normals, gap_mask = crop_for_forest_checkpoint(incomplete, (0., 0.))
    yaw = np.arctan2(2., 3.)
    start, goal = np.float32([-3., -2., yaw]), np.float32([3., 2., yaw])
    with tempfile.TemporaryDirectory() as tmp:
        expected = training_input(Path(tmp), layers, start, goal)
    result = {"kind": "pre_forward_input_check", "model_draws": 0, "archive": archive, "world_normal": normal.tolist(),
              "canonical_heading_deg": float(np.rad2deg(yaw)), "terrain_decode_max_abs_error": data_error,
              "terrain_decode_xy_error_m": coords_error, "stages": {}}
    for name, path in CHECKPOINTS.items():
        metadata = torch.load(str(path), map_location="cpu", mmap=True, weights_only=False)
        production = capture_world_input(metadata, terrain, start, goal)
        production_gap = capture_world_input(metadata, incomplete, start, goal)
        adapted = capture(metadata, adapted_normals, adapted_mask, start, goal)
        gap = capture(metadata, gap_normals, gap_mask, start, goal)
        cell = (60, 60)
        result["stages"][name] = {"checkpoint": str(path.relative_to(ROOT)),
                                  "production_vs_training": comparison(production, expected),
                                  "production_vs_diagnostic_adapter": comparison(production, adapted),
                                  "missing_production_vs_diagnostic_adapter": comparison(production_gap, gap),
                                  "withheld_rectangle_vs_complete_training_reference": comparison(production_gap, expected),
                                  "canonical_cell_row_col": list(cell),
                                  "training_xyzm": expected[:,cell[0],cell[1]].tolist(),
                                  "deployment_xyzm": production[:,cell[0],cell[1]].tolist()}
    # A slope with mixed legal/illegal yaw bins checks both branches, unlike the input plane above.
    angle, tilt = np.deg2rad([27.,35.])
    yaw_probe = np.asarray([np.sin(tilt)*np.cos(angle), np.sin(tilt)*np.sin(angle), np.cos(tilt)])
    def get_bins(fn, n):
        return fn(*(np.array([[v]]) for v in n), yaw_bins=36)[0, 0].numpy()

    world_field = get_bins(compute_world_map_yaw_bins, yaw_probe)
    stored_field = get_bins(compute_map_yaw_bins, yaw_probe * STORAGE_SIGN)
    reversed_xy_field = get_bins(compute_world_map_yaw_bins, yaw_probe * STORAGE_SIGN)
    result["yaw_diagnostic"] = {"bins": 36, "world_safe_bins": int(world_field.sum()),
                                "world_vs_stored_entry_changed_bins": int((world_field!=stored_field).sum()),
                                "world_vs_horizontal_flip_changed_bins": int((world_field!=reversed_xy_field).sum())}
    checks = ("production_vs_training", "production_vs_diagnostic_adapter", "missing_production_vs_diagnostic_adapter")
    result["passed"] = bool(max(archive["max_abs_error_saved_at_same_row_col"]) == 0
        and archive["max_abs_error_world_normal_from_elevation_gradient"] < 1e-4
        and data_error == 0 and coords_error < 1e-9 and all(s[k]["max_abs_error_all"] < 1e-5
                                                            for s in result["stages"].values() for k in checks))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    record = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(record + "\n")
    print(record)
    if not result["passed"]:
        raise SystemExit("Vehicle planner inputs did not match the forest input contract")


if __name__ == "__main__":
    main()
