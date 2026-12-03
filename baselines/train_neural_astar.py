"""Train the official Neural A* model on MPT partial-observation tasks.

The official project stores every maze and shortest-path label in one static
NPZ file.  MPT changes the UAV observation once per epoch, so materializing
that format would freeze the augmentation and duplicate a large dataset.  This
entry point keeps the official model, search, Moore mechanism, dilation, loss,
and optimizer while producing the same four tensors on demand.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, default_collate

from baselines.common import world_to_grid
from baselines.neural_astar import (
    ARCHITECTURE,
    build_official_model,
    forward_official_model,
    prepare_official_runtime,
)
from baselines.neural_astar_data import moore_labels, pcseg_training_mask
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle, normalize_mask
from path_meanflow.config import MAP_CONFIG, MAP_RESOLUTION, SAFETY_COST_CONFIG
from path_meanflow.perception.uav_survey import generate_survey_mask


DEFAULT_DATASET_ROOT = Path("data/stage1_combined")
DEFAULT_SEED = 20260821
OFFICIAL_TRAIN_TMAX = 0.25
MASK_SEED_SCHEDULE = "base_mask_seed + epoch + item * 1_000_003"


def _domain(environment: str) -> str:
    return environment.split("_env", 1)[0]


def balanced_environment_subset(
    environments: Sequence[str], count: int, *, seed: int
) -> List[str]:
    """Choose a deterministic, approximately domain-balanced environment set."""

    names = sorted(str(name) for name in environments)
    count = int(count)
    if count <= 0:
        raise ValueError("environment count must be positive")
    if count > len(names):
        raise ValueError(f"requested {count} environments, only {len(names)} available")

    grouped: Dict[str, List[str]] = defaultdict(list)
    for name in names:
        grouped[_domain(name)].append(name)
    rng = random.Random(int(seed))
    for group in grouped.values():
        rng.shuffle(group)

    chosen: List[str] = []
    domains = sorted(grouped)
    while len(chosen) < count:
        progressed = False
        for domain in domains:
            if grouped[domain] and len(chosen) < count:
                chosen.append(grouped[domain].pop())
                progressed = True
        if not progressed:
            break
    return sorted(chosen)


def discover_split_environments(split_dir: Path) -> List[str]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"dataset split is missing: {split_dir}")
    names = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
    if not names:
        raise FileNotFoundError(f"dataset split has no environments: {split_dir}")
    return names


def frozen_stage1_environment_split(
    dataset_root: Path,
    *,
    seed: int,
    train_count: int = 240,
    validation_count: int = 60,
) -> Dict[str, List[str]]:
    """Reproduce the environment-disjoint Stage-1 split without training imports."""

    dataset_root = Path(dataset_root)
    train = discover_split_environments(dataset_root / "train")
    validation = discover_split_environments(dataset_root / "val")
    if train != validation:
        raise ValueError("Stage-1 train/val environment names differ")
    if int(train_count) <= 0 or int(validation_count) <= 0:
        raise ValueError("frozen environment counts must be positive")
    if int(train_count) + int(validation_count) > len(train):
        raise ValueError("frozen environment counts exceed available environments")
    shuffled = list(train)
    random.Random(int(seed)).shuffle(shuffled)
    return {
        "train": sorted(shuffled[: int(train_count)]),
        "validation": sorted(
            shuffled[int(train_count) : int(train_count) + int(validation_count)]
        ),
    }


class MPTNeuralAstarDataset(Dataset):
    """Online adapter from physical-frame MPT tasks to official Neural A* tensors."""

    def __init__(
        self,
        dataset_root: Path,
        split: str,
        *,
        environments: Sequence[str],
        task_count: int = 0,
        seed: int = DEFAULT_SEED,
        mask_seed: int = DEFAULT_SEED,
        p_mask: float = 0.5,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.split = str(split)
        self.base_mask_seed = int(mask_seed)
        self.p_mask = float(p_mask)
        self.epoch = 0
        split_dir = self.dataset_root / self.split
        available = discover_split_environments(split_dir)
        requested = sorted(str(name) for name in environments)
        missing = sorted(set(requested) - set(available))
        if missing:
            raise ValueError(f"requested environments are missing from {split_dir}: {missing}")
        if not requested:
            raise ValueError("at least one environment is required")

        task_count = int(task_count)
        if task_count < 0:
            raise ValueError("task_count must be zero or positive")
        if task_count > 0:
            if task_count > len(requested):
                raise ValueError(
                    "diagnostic task_count cannot exceed its environment count"
                )
            self.environments = balanced_environment_subset(
                requested, task_count, seed=int(seed)
            )
        else:
            self.environments = requested

        rng = random.Random(int(seed) + (0 if self.split == "train" else 1))
        self.samples: List[tuple[str, int]] = []
        for environment in self.environments:
            path_ids = sorted(
                int(path.stem.split("_", 1)[1])
                for path in (split_dir / environment).glob("path_*.p")
            )
            if not path_ids:
                raise FileNotFoundError(f"no path files in {split_dir / environment}")
            if task_count > 0:
                self.samples.append((environment, rng.choice(path_ids)))
            else:
                self.samples.extend((environment, path_id) for path_id in path_ids)
        self._environment_cache: Dict[str, Dict[str, object]] = {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_environment(self, environment: str) -> Dict[str, object]:
        if environment in self._environment_cache:
            return self._environment_cache[environment]
        map_file = self.dataset_root / self.split / environment / "map.p"
        with map_file.open("rb") as handle:
            payload = pickle.load(handle)
        tensor = np.asarray(payload["tensor"], dtype=np.float32)
        if tensor.shape[:2] != tuple(MAP_CONFIG.map_shape):
            raise ValueError(f"unexpected map shape in {map_file}: {tensor.shape}")
        bounds = tuple(payload.get("bounds", MAP_CONFIG.bounds))
        resolution = float(payload.get("resolution", MAP_RESOLUTION))
        if not np.allclose(bounds, MAP_CONFIG.bounds, atol=1e-6, rtol=0.0):
            raise ValueError(f"unexpected map bounds in {map_file}: {bounds}")
        if not np.isclose(resolution, MAP_RESOLUTION, atol=1e-6, rtol=0.0):
            raise ValueError(f"unexpected map resolution in {map_file}: {resolution}")
        result: Dict[str, object] = {
            "shape": tensor.shape[:2],
            "bounds": bounds,
            "resolution": resolution,
            "mask": (
                normalize_mask(payload["mask"], tensor.shape[:2], source=str(map_file))
                if "mask" in payload
                else np.ones(tensor.shape[:2], dtype=np.float32)
            ),
            "pcseg": payload.get("obstacle_mask"),
            "elevation": tensor[..., 0],
            "normals": tensor[..., 1:4],
            "valid_mask": payload.get("valid_mask"),
        }
        self._environment_cache[environment] = result
        return result

    @staticmethod
    def _require_in_bounds(point: np.ndarray, bounds, *, label: str) -> None:
        xmin, xmax, ymin, ymax = (float(value) for value in bounds)
        x, y = (float(point[0]), float(point[1]))
        if not (xmin <= x < xmax and ymin <= y < ymax):
            raise ValueError(f"physical {label} is outside map bounds: {(x, y)}")

    def __getitem__(self, item: int):
        environment, path_id = self.samples[int(item)]
        env_dir = self.dataset_root / self.split / environment
        with (env_dir / f"path_{path_id}.p").open("rb") as handle:
            path_payload = pickle.load(handle)
        trajectory = np.asarray(path_payload["path"], dtype=np.float32)
        if trajectory.ndim != 2 or trajectory.shape[0] < 2 or trajectory.shape[1] < 2:
            raise ValueError(f"invalid physical trajectory: {trajectory.shape}")
        env = self._load_environment(environment)
        shape = tuple(env["shape"])
        bounds = tuple(env["bounds"])
        source_mask = (
            normalize_mask(path_payload["mask"], shape, source=f"path_{path_id}.p")
            if "mask" in path_payload
            else np.asarray(env["mask"], dtype=np.float32)
        )
        survey_seed = self.base_mask_seed + self.epoch + int(item) * 1_000_003
        resolution = float(env["resolution"])
        radius = SAFETY_COST_CONFIG.vehicle_radius_meters
        if env["pcseg"] is None:
            uav_mask = generate_survey_mask(
                shape, trajectory, survey_seed, bounds=bounds,
                resolution=resolution, p_mask=self.p_mask, vehicle_radius_m=radius,
                require_trajectory_clear=True,
            )
            maze = erode_mask_for_vehicle(
                source_mask * uav_mask, vehicle_radius_meters=radius, resolution=resolution,
            )
        else:
            valid = source_mask > 0.5
            if env["valid_mask"] is not None:
                valid &= env["valid_mask"]
            maze = pcseg_training_mask(
                env["elevation"], env["normals"], env["pcseg"], valid, trajectory[0], trajectory[-1],
                seed=survey_seed, bounds=bounds, resolution=resolution, p_mask=self.p_mask, radius=radius,
            )
        maze = maze.astype(np.float32)
        start_pose = trajectory[0]
        goal_pose = trajectory[-1]
        self._require_in_bounds(start_pose, bounds, label="start")
        self._require_in_bounds(goal_pose, bounds, label="goal")
        start = world_to_grid(float(start_pose[0]), float(start_pose[1]), shape=maze.shape)
        goal = world_to_grid(float(goal_pose[0]), float(goal_pose[1]), shape=maze.shape)
        if maze[start] < 0.5 or maze[goal] < 0.5:
            if env["pcseg"] is not None:
                return None
            raise ValueError(
                f"physical task endpoint is outside the final mask: "
                f"{environment}/path_{path_id}, start={start}, goal={goal}"
            )

        policies, distances = moore_labels(maze, goal)
        if distances[0, 0, start[0], start[1]] < 0:
            if env["pcseg"] is not None:
                return None
            raise ValueError(
                f"physical task is disconnected: {environment}/path_{path_id}"
            )
        start_map = np.zeros((1, *maze.shape), dtype=np.float32)
        goal_map = np.zeros((1, *maze.shape), dtype=np.float32)
        start_map[(0, *start)] = 1.0
        goal_map[(0, *goal)] = 1.0
        return (
            torch.from_numpy(maze[None]),
            torch.from_numpy(start_map),
            torch.from_numpy(goal_map),
            torch.from_numpy(policies[0]),
            torch.from_numpy(distances[0]),
        )


def _optimal_trajectory(
    start_maps: torch.Tensor,
    goal_maps: torch.Tensor,
    policies: torch.Tensor,
    mechanism,
) -> torch.Tensor:
    from planning_experiment.utils.data import get_opt_trajs

    trajectory = get_opt_trajs(
        start_maps.detach().cpu().numpy(),
        goal_maps.detach().cpu().numpy(),
        policies.detach().cpu().numpy(),
        mechanism,
    )
    return torch.from_numpy(trajectory).to(start_maps.device, dtype=torch.float32)


def _dilate_optimal_trajectory(
    optimal: torch.Tensor, maze: torch.Tensor, mechanism
) -> torch.Tensor:
    """Apply the official Moore dilation without dropping a size-one batch."""

    batch_size = int(optimal.shape[0])
    neighbor_filter = mechanism.get_neighbor_filter().type_as(optimal)
    neighbor_filter = torch.repeat_interleave(neighbor_filter, batch_size, dim=0)
    expanded = F.conv2d(
        optimal[:, 0].unsqueeze(0),
        neighbor_filter,
        padding=1,
        groups=batch_size,
    ).squeeze(0).unsqueeze(1)
    return torch.clamp(expanded, 0, 1) * maze


def _loss_for_batch(model, batch, device: torch.device) -> torch.Tensor:
    from planning_experiment.planners._il_utils import L1Loss

    maze, start_map, goal_map, policies, _distances = batch
    maze = maze.to(device)
    start_map = start_map.to(device)
    goal_map = goal_map.to(device)
    optimal = _optimal_trajectory(start_map, goal_map, policies, model.mechanism)
    optimal = _dilate_optimal_trajectory(optimal, maze, model.mechanism)
    histories, _paths, _costs = forward_official_model(
        model, maze, start_map, goal_map
    )
    return L1Loss(histories, optimal)


def _collate_reachable(samples):
    reachable = [sample for sample in samples if sample is not None]
    return (default_collate(reachable) if reachable else None, len(samples) - len(reachable))


def _mean_validation_loss(model, loader: Iterable, device: torch.device) -> tuple[float, int]:
    model.eval()
    # Official inference searches the whole grid.  Validation here measures the
    # training objective with the official training horizon, so a small GPU
    # preflight does not turn into a full benchmark.
    model.astar.train()
    total_loss = 0.0
    count = skipped = 0
    with torch.no_grad():
        for batch, rejected in loader:
            skipped += rejected
            if batch is not None:
                size = len(batch[0])
                total_loss += float(_loss_for_batch(model, batch, device).item()) * size
                count += size
    model.astar.eval()
    return total_loss / count, skipped


def _training_config(args):
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()}


def _checkpoint_payload(
    model,
    optimizer,
    *,
    args: argparse.Namespace,
    environment_split: Dict[str, List[str]],
    epoch: int,
    updates: int,
    best_validation_loss: float,
    best_state: Dict[str, torch.Tensor],
) -> Dict[str, object]:
    current_state = {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }
    return {
        "epoch": int(epoch),
        "updates": int(updates),
        "best_validation_loss": float(best_validation_loss),
        "best_state_dict": best_state,
        "model_state_dict": current_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "preflight_only": bool(args.preflight_only),
        "official_source_commit": "ff7ef1684facb451662e942aaa4978432a1cbead",
        "architecture": dict(ARCHITECTURE),
        "training": _training_config(args),
        "environment_split": environment_split,
        "coordinate_frame": "physical_map_frame",
        "mask_seed_schedule": MASK_SEED_SCHEDULE,
    }


def _save_checkpoint(payload: Dict[str, object], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)


def train(args: argparse.Namespace) -> Dict[str, object]:
    wall_started = time.perf_counter()
    prepare_official_runtime()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not visible in this process")

    if args.all_split_environments:
        environment_split = {
            "train": discover_split_environments(args.dataset_root / "train"),
            "validation": discover_split_environments(args.dataset_root / "val"),
        }
    else:
        environment_split = frozen_stage1_environment_split(
            args.dataset_root, seed=args.seed, train_count=args.train_environments,
            validation_count=args.validation_environments,
        )
    train_set = MPTNeuralAstarDataset(
        args.dataset_root,
        "train",
        environments=environment_split["train"],
        task_count=args.train_tasks,
        seed=args.seed,
        mask_seed=args.mask_seed,
        p_mask=args.p_mask,
    )
    validation_set = MPTNeuralAstarDataset(
        args.dataset_root,
        "val",
        environments=environment_split["validation"],
        task_count=args.validation_tasks,
        seed=args.seed,
        mask_seed=args.mask_seed,
        p_mask=args.p_mask,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=_collate_reachable,
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = DataLoader(
        validation_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_collate_reachable,
    )

    model = build_official_model().to(device)
    model.astar.Tmax = float(args.train_tmax)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=args.learning_rate)
    start_epoch = 0
    updates = 0
    best_validation_loss = float("inf")
    best_state: Dict[str, torch.Tensor] = {}
    previous_summary = {}
    if args.resume is not None:
        resume = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        start_epoch = int(resume["epoch"]) + 1
        updates = int(resume.get("updates", 0))
        best_validation_loss = float(
            resume.get("best_validation_loss", float("inf"))
        )
        best_state = {
            name: value.detach().cpu()
            for name, value in resume.get("best_state_dict", {}).items()
        }
        previous_metadata = args.resume.with_suffix(args.resume.suffix + ".json")
        if previous_metadata.is_file():
            previous_summary = json.loads(previous_metadata.read_text())
            if int(previous_summary["updates"]) != updates:
                raise ValueError("Resume metadata and checkpoint updates differ")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    losses: List[float] = []
    update_seconds: List[float] = []
    history: List[Dict[str, float]] = list(previous_summary.get("history", []))
    output = Path(args.output)
    last_output = output.with_name(f"{output.stem}_last{output.suffix}")
    epoch_limit = (
        start_epoch + max(1, int(np.ceil(args.max_updates / max(len(train_loader), 1))))
        if args.preflight_only
        else int(args.epochs)
    )
    last_validation_loss = float("nan")
    patience_best = float("inf")
    epochs_without_improvement = 0
    for record in history:
        if record["validation_loss"] < patience_best - args.min_delta:
            patience_best = record["validation_loss"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
    stop_reason = "epoch_budget"
    for epoch in range(start_epoch, epoch_limit):
        train_set.set_epoch(epoch)
        model.train()
        epoch_losses: List[float] = []
        skipped_train = 0
        for batch, rejected in train_loader:
            skipped_train += rejected
            if batch is None:
                continue
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = _loss_for_batch(model, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite Neural A* loss at update {updates}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 40.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(
                    f"non-finite Neural A* gradient at update {updates}"
                )
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            update_seconds.append(time.perf_counter() - started)
            losses.append(float(loss.item()))
            epoch_losses.append(losses[-1])
            updates += 1
            if updates == 1 or updates % args.log_every == 0:
                target = args.max_updates if args.preflight_only else "full"
                print(
                    f"epoch={epoch} update={updates}/{target} "
                    f"loss={losses[-1]:.6f} seconds={update_seconds[-1]:.3f}",
                    flush=True,
                )
            if args.max_updates is not None and updates >= args.max_updates:
                break
        if not epoch_losses:
            break
        if not args.preflight_only:
            validation_set.set_epoch(0)
            last_validation_loss, skipped_val = _mean_validation_loss(
                model, validation_loader, device
            )
            epoch_train_loss = float(np.mean(epoch_losses))
            history.append(
                {
                    "epoch": float(epoch),
                    "updates": updates,
                    "train_loss": epoch_train_loss,
                    "validation_loss": last_validation_loss,
                    "skipped_train": skipped_train,
                    "skipped_validation": skipped_val,
                }
            )
            improved = last_validation_loss < best_validation_loss
            if improved:
                best_validation_loss = last_validation_loss
                best_state = {
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                }
            payload = _checkpoint_payload(
                model,
                optimizer,
                args=args,
                environment_split=environment_split,
                epoch=epoch,
                updates=updates,
                best_validation_loss=best_validation_loss,
                best_state=best_state,
            )
            _save_checkpoint(payload, last_output)
            if improved:
                _save_checkpoint(payload, output)
            print(
                f"epoch={epoch} train_loss={epoch_train_loss:.6f} "
                f"validation_loss={last_validation_loss:.6f} best={improved}",
                flush=True,
            )
            if last_validation_loss < patience_best - args.min_delta:
                patience_best = last_validation_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if args.patience and epochs_without_improvement >= args.patience:
                stop_reason = "validation_plateau"
                break
        if args.max_updates is not None and updates >= args.max_updates:
            break

    final_epoch = epoch if "epoch" in locals() else start_epoch - 1
    if args.preflight_only:
        validation_set.set_epoch(0)
        last_validation_loss, _ = _mean_validation_loss(model, validation_loader, device)
        best_validation_loss = last_validation_loss
        best_state = {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        }
        payload = _checkpoint_payload(
            model,
            optimizer,
            args=args,
            environment_split=environment_split,
            epoch=final_epoch,
            updates=updates,
            best_validation_loss=best_validation_loss,
            best_state=best_state,
        )
        _save_checkpoint(payload, output)
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    peak_memory = max(peak_memory, int(previous_summary.get("peak_cuda_memory_bytes", 0)))
    previous_updates = int(previous_summary.get("updates", 0))
    total_update_seconds = (sum(update_seconds) +
                            previous_updates * float(previous_summary.get("mean_update_seconds", 0)))

    summary: Dict[str, object] = {
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "train_tasks": len(train_set),
        "validation_tasks": len(validation_set),
        "train_domains": dict(
            sorted(
                (domain, sum(_domain(name) == domain for name in train_set.environments))
                for domain in {_domain(name) for name in train_set.environments}
            )
        ),
        "updates": updates,
        "epochs_touched": len(history) or final_epoch - start_epoch + 1,
        "first_loss": previous_summary.get("first_loss", losses[0]),
        "last_loss": losses[-1],
        "validation_loss": last_validation_loss,
        "best_validation_loss": best_validation_loss,
        "mean_update_seconds": total_update_seconds / (previous_updates + len(update_seconds)),
        "wall_time_s": float(previous_summary.get("wall_time_s", 0)) + time.perf_counter() - wall_started,
        "peak_cuda_memory_bytes": peak_memory,
        "checkpoint": str(output),
        "preflight_only": bool(args.preflight_only),
        "mask_seed_schedule": MASK_SEED_SCHEDULE,
        "coordinate_frame": "physical_map_frame",
        "environment_split_seed": int(args.seed),
        "history": history,
        "stop_reason": stop_reason,
        "training": _training_config(args),
        "environment_counts": {key: len(value) for key, value in environment_split.items()},
        "observation": "pcseg_uav_survey_endpoint_only" if args.all_split_environments else "uav_survey",
    }
    summary_path = output.with_suffix(output.suffix + ".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--mask-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--p-mask", type=float, default=0.5)
    parser.add_argument("--train-environments", type=int, default=240)
    parser.add_argument("--validation-environments", type=int, default=60)
    parser.add_argument("--all-split-environments", action="store_true")
    parser.add_argument("--train-tasks", type=int, default=32)
    parser.add_argument("--validation-tasks", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--train-tmax", type=float, default=OFFICIAL_TRAIN_TMAX)
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.output is None:
        args.output = (
            Path(tempfile.gettempdir()) / "neural_astar_preflight.pth"
            if args.preflight_only
            else Path("baselines/checkpoints/neural_astar_mpt.pth")
        )
    if not 0.0 <= args.p_mask <= 1.0:
        raise ValueError("--p-mask must be in [0,1]")
    if args.batch_size <= 0 or args.log_every <= 0:
        raise ValueError("--batch-size and --log-every must be positive")
    if args.max_updates is not None and args.max_updates <= 0:
        raise ValueError("--max-updates must be positive when provided")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.patience < 0 or args.min_delta < 0:
        raise ValueError("--patience and --min-delta must be non-negative")
    if not 0.0 < args.train_tmax <= 1.0:
        raise ValueError("--train-tmax must be in (0,1]")
    if args.preflight_only:
        if args.max_updates is None:
            raise ValueError("preflight requires --max-updates")
    else:
        if args.epochs <= 0:
            raise ValueError("formal training requires positive --epochs")
        if args.train_tasks != 0 or args.validation_tasks != 0:
            raise ValueError(
                "formal training requires --train-tasks 0 --validation-tasks 0"
            )
    train(args)


if __name__ == "__main__":
    main()
