"""Forest pcseg contexts in a deterministic task-aligned frame."""

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from path_meanflow.config import (
    CANONICAL_MAP_CONFIG as GRID, MAP_CONFIG as WORLD, SAFETY_COST_CONFIG as SAFETY,
    DEFAULT_MASK_SEED, STABILITY_MAP_FILENAME, discover_environments,
)
from path_meanflow.geometry.boundary_path import BoundaryConstrainedPathRepresentation
from path_meanflow.geometry.canonical import canonicalize_map, canonicalize_trajectory
from path_meanflow.geometry.target_fit import ConstrainedTargetCache, RejectedTarget, fitting_matrices, rejection_reasons
from path_meanflow.perception.raster_inputs import MASK_NOISE_SEED_OFFSET, build_masked_normal_input, erode_mask_for_vehicle
from path_meanflow.geometry.raster import polyline_cells
from path_meanflow.perception.uav_survey import generate_survey_mask, place_counterfactual_obstacles
from path_meanflow.physics.stability_map import stability_cache_is_compatible, stability_source_map_sha256


def read_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def trajectory_is_allowed(points, mask, *, bounds=GRID.bounds, resolution=GRID.resolution):
    cells, inside = polyline_cells(points, mask.shape, bounds, resolution)
    return inside and bool((mask[cells] > 0.5).all())


@dataclass(frozen=True)
class ForestScene:
    raster: np.ndarray
    obstacle: np.ndarray
    allowed: np.ndarray
    known: np.ndarray
    cost_map: np.ndarray | None


class ForestDataset(Dataset):
    """Read training demonstrations or endpoint manifests from train/val only."""

    def __init__(self, root=WORLD.dataset_root, split="train", *, extra_obstacles, p_mask,
                 mask_seed=DEFAULT_MASK_SEED,
                 target_cache=None, environments=None, with_stability=True, counterfactual_pairing=False,
                 counterfactual_pairs_per_batch=None):
        if split not in ("train", "val"):
            raise ValueError("ForestDataset accepts the development train and val splits")
        self.root = Path(root) / split
        self.environments = tuple(discover_environments(self.root) if environments is None else environments)
        self.extra_obstacles = extra_obstacles
        self.p_mask = p_mask
        self.mask_seed = mask_seed
        self.with_stability = with_stability
        self.targets = target_cache
        self.counterfactual_pairing = counterfactual_pairing
        self.counterfactual_pairs_per_batch = counterfactual_pairs_per_batch
        self.representation = BoundaryConstrainedPathRepresentation() if target_cache else None
        self.epoch_variant = 0
        self.mask_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self._scenes = {}
        self._endpoints = {}
        self.contexts = []
        for environment in self.environments:
            directory = self.root / environment
            if self.targets is not None:
                indices = sorted(int(path.stem.removeprefix("path_")) for path in directory.glob("path_*.p")
                                 if path.stem.removeprefix("path_").isdigit())
            else:
                records = read_pickle(directory / "map.p").get("task_endpoints")
                if records is None:
                    records = json.loads((directory / "task_endpoints.json").read_text(encoding="utf-8"))
                self._endpoints[environment] = {int(key): value for key, value in records.items()}
                indices = sorted(self._endpoints[environment])
            if not indices:
                raise ValueError(f"No forest tasks in {directory}")
            self.contexts.extend((environment, index) for index in indices)

    def __len__(self):
        return len(self.contexts)

    def _scene(self, environment):
        if environment in self._scenes:
            return self._scenes[environment]
        directory = self.root / environment
        map_path = directory / "map.p"
        raw = read_pickle(map_path)
        raster = np.asarray(raw["tensor"], dtype=np.float32)
        if (raster.shape != (*WORLD.map_shape, 4)
                or not np.allclose(raw.get("bounds", WORLD.bounds), WORLD.bounds, rtol=0, atol=1e-6)
                or not np.isclose(raw.get("resolution", WORLD.resolution), WORLD.resolution, rtol=0, atol=1e-6)
                or not np.isfinite(raster[..., 1:4]).all()):
            raise ValueError(f"Unexpected forest raster geometry or normals in {map_path}")
        stability = None
        if self.with_stability or self.targets is not None:
            with np.load(directory / STABILITY_MAP_FILENAME) as cache:
                if not stability_cache_is_compatible(
                    cache, map_shape=WORLD.map_shape, resolution=WORLD.resolution, yaw_bins=WORLD.yaw_bins,
                    yaw_weight=SAFETY.yaw_esdf_weight, source_map_sha256=stability_source_map_sha256(map_path),
                ):
                    raise ValueError(f"Stability field does not match {map_path}")
                stability = np.asarray(cache["cost_map"], dtype=np.float32)
        allowed = np.asarray(raw.get("mask", np.ones(WORLD.map_shape))) > 0.5
        scene = ForestScene(raster, np.asarray(raw["obstacle_mask"]) > 0.5, allowed,
                            np.asarray(raw["valid_mask"], dtype=bool), stability)
        self._scenes[environment] = scene
        return scene

    def __getitem__(self, index):
        return self.get_item(index, mask_variant=self.epoch_variant)

    def __getitems__(self, indices):
        pairs = self.counterfactual_pairs_per_batch
        if pairs is None:
            return [self[index] for index in indices]
        # Use the ordinary survey RNG and encoding on the unpaired slots.
        items = [self.get_item(index, mask_variant=self.epoch_variant,
                               extra_obstacles="none" if slot < pairs else self.extra_obstacles)
                 for slot, index in enumerate(indices)]
        for index, item in zip(indices, items):
            item["environment"] = self.contexts[index][0]
        return items

    def get_item(self, index, *, mask_variant=0, return_mask_metadata=False, extra_obstacles=None):
        environment, path_index = self.contexts[index]
        scene = self._scene(environment)
        demonstration = self.targets is not None
        allowed = scene.allowed
        if demonstration:
            path_file = self.root / environment / f"path_{path_index}.p"
            data = read_pickle(path_file)
            physical_path = np.asarray(data["path"], dtype=np.float32)[:, :3].copy()
            physical_path[:, 2] = (physical_path[:, 2] + np.pi) % (2 * np.pi) - np.pi
            endpoints = torch.from_numpy(physical_path[[0, -1]])
            allowed = np.asarray(data.get("mask", allowed)) > 0.5
        else:
            endpoints = torch.as_tensor(self._endpoints[environment][path_index], dtype=torch.float32)
        start, goal = endpoints.unbind()
        local = canonicalize_trajectory(endpoints, start, goal)

        def align(raster, *, normals=None, mode="nearest"):
            return canonicalize_map(
                torch.from_numpy(np.asarray(raster, dtype=np.float32)), start, goal,
                source_bounds=WORLD.bounds, output_bounds=GRID.bounds, output_size=GRID.map_shape,
                normal_channels=normals, mode=mode,
            )

        canonical = align(scene.raster.transpose(2, 0, 1), normals=(1, 2, 3), mode="bilinear")
        values = canonical.values.numpy()
        support = canonical.valid_mask[0].numpy() > 0.999
        allowed = erode_mask_for_vehicle(allowed, resolution=WORLD.resolution)
        obstacle, source = align(np.stack((scene.obstacle, allowed))).values.numpy()
        support &= source > 0.5

        dense = None
        required_paths = ()
        if demonstration:
            local_demo = canonicalize_trajectory(torch.from_numpy(physical_path), start, goal).numpy()
            if not trajectory_is_allowed(local_demo, canonical.valid_mask[0].numpy()):
                return RejectedTarget(index, ("canonical_demo_out_of_support",))
            map_data = dict(valid_mask=scene.known, bounds=WORLD.bounds, resolution=WORLD.resolution)
            target, metrics = self.targets.get(
                path_file, physical_path, map_data, torch.from_numpy(scene.cost_map), self.representation,
            )
            reasons = rejection_reasons(metrics)
            if reasons:
                return RejectedTarget(index, reasons)
            controls = self.representation.decode_control_points(target, local[0], local[1])[0].numpy()
            dense = (fitting_matrices()["audit"][0][::10] @ controls).astype(np.float32)
            required_paths = (local_demo,)

        seed = self.mask_seed + int(self.mask_epoch) + int(index) * 1_000_003 + int(mask_variant) * 15_485_863
        visible, metadata = generate_survey_mask(
            GRID.map_shape, dense, seed, elevation=values[0], base_obstacle_mask=obstacle,
            bounds=GRID.bounds, resolution=GRID.resolution, p_mask=self.p_mask,
            vehicle_radius_m=SAFETY.vehicle_radius_meters, endpoint_corridor_m=SAFETY.endpoint_mask_corridor_meters,
            require_trajectory_clear=demonstration,
            extra_obstacles=self.extra_obstacles if extra_obstacles is None else extra_obstacles,
            start_pose=local[0].numpy(), goal_pose=local[1].numpy(),
            configuration_support=support, additional_required_paths=required_paths, return_metadata=True,
        )
        mask = (support & (erode_mask_for_vehicle(visible, resolution=GRID.resolution) > 0.5)).astype(np.float32)
        if demonstration:
            if metadata["pcseg_obstacle_demo_conflict"]:
                return RejectedTarget(index, ("pcseg_obstacle_demo_conflict",))
            if not metadata["demo_mask_valid"] or not trajectory_is_allowed(dense, mask):
                return RejectedTarget(index, ("target_mask",))
        encoded = build_masked_normal_input(values[1:4].transpose(1, 2, 0), mask, seed + MASK_NOISE_SEED_OFFSET)
        item = dict(
            map=torch.from_numpy(encoded).permute(2, 0, 1),
            mask=torch.from_numpy(mask), start_pose=local[0], goal_pose=local[1],
            physical_start_pose=start, physical_goal_pose=goal,
            config_space_connected=torch.tensor(metadata["config_space_connected"]),
        )
        if demonstration:
            item["path_coordinates"] = target.reshape(22, 2)
        if self.with_stability:
            item["cost_map"] = torch.from_numpy(scene.cost_map)
        if self.counterfactual_pairing:
            item.update(canonical_normals=torch.from_numpy(values[1:4]),
                        canonical_visible=torch.from_numpy(visible > 0.5),
                        canonical_support=torch.from_numpy(support),
                        canonical_elevation=torch.from_numpy(values[0]),
                        mask_noise_seed=seed + MASK_NOISE_SEED_OFFSET)
        if return_mask_metadata:
            item["mask_metadata"] = metadata
        return item


def counterfactual_observation(batch, index, path, rng, extra_clutter_prob):
    visible = batch["canonical_visible"][index].numpy()
    support = batch["canonical_support"][index].numpy()
    endpoints = np.stack([batch[key][index].numpy() for key in ("start_pose", "goal_pose")])
    obstacles, placed = place_counterfactual_obstacles(
        visible, support, batch["canonical_elevation"][index].numpy(), endpoints, path, rng,
        bounds=GRID.bounds, resolution=GRID.resolution, vehicle_radius_m=SAFETY.vehicle_radius_meters,
        endpoint_corridor_m=SAFETY.endpoint_mask_corridor_meters, extra_clutter_prob=extra_clutter_prob,
    )
    mask = erode_mask_for_vehicle(visible & ~obstacles, resolution=GRID.resolution) * support
    normals = batch["canonical_normals"][index].numpy().transpose(1, 2, 0)
    encoded = build_masked_normal_input(normals, mask, int(batch["mask_noise_seed"][index]))
    return torch.from_numpy(encoded).permute(2, 0, 1), torch.from_numpy(mask), placed


def limit_contexts(dataset, count):
    return Subset(dataset, range(min(len(dataset), count))) if count is not None else dataset


def validation_indices(dataset, count, seed):
    """Freeze one task per terrain using the published Stage 2 selection rule."""
    by_environment = {}
    for index, (environment, _) in enumerate(dataset.contexts):
        by_environment.setdefault(environment, []).append(index)
    environments = sorted(by_environment)[:count]
    if len(environments) != count:
        raise ValueError(f"Requested {count} validation terrains, found {len(environments)}")
    return [random.Random(f"{seed}:{env}:stage2-validation").choice(by_environment[env]) for env in environments]
