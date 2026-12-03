"""Run the official ICML-2021 Neural A* model on an MPT planning task."""

from __future__ import annotations

import collections.abc
import sys
import types
from time import perf_counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from baselines.neural_astar_data import path_map_to_world, task_to_maps


REPO = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = REPO / "baselines" / "third_party" / "neural-astar"
OFFICIAL_SMP = OFFICIAL_ROOT / "thirdparty" / "segmentation_models_pytorch"
OFFICIAL_PYTHON = OFFICIAL_ROOT / "thirdparty" / "python"
DEFAULT_CHECKPOINT = REPO / "baselines" / "checkpoints" / "neural_astar_mpt.pth"
FOREST_CHECKPOINT = REPO / "baselines" / "checkpoints" / "neural_astar_forest_pcseg.pth"
ARCHITECTURE = {
    "encoder_input": "m+",
    "encoder_arch": "Unet",
    "encoder_backbone": "vgg16_bn",
    "encoder_depth": 4,
    "ignore_obstacles": True,
    "learn_obstacles": False,
    "g_ratio": 0.5,
    "Tmax": 1.0,
    "detach_g": True,
}

_MODEL_CACHE: Dict[Tuple[str, str], Tuple[Any, Dict[str, Any], torch.device]] = {}
ENCODER_STRIDE = 16


def prepare_official_runtime() -> None:
    """Expose only the dependencies pinned by the vendored official source."""

    required = (OFFICIAL_ROOT, OFFICIAL_SMP, OFFICIAL_PYTHON)
    missing = [str(path) for path in required if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Neural A* official runtime is incomplete; missing: " + ", ".join(missing)
        )
    for path in reversed(required):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)

    # The official timm==0.1.20 imports torch._six, removed after PyTorch 1.x.
    # Recreate only the symbol it uses; model/search behavior remains upstream.
    if "torch._six" not in sys.modules:
        shim = types.ModuleType("torch._six")
        shim.container_abcs = collections.abc
        sys.modules["torch._six"] = shim


def build_official_model():
    prepare_official_runtime()
    from planning_experiment.planners.astar import NeuralAstar
    from planning_experiment.utils.mechanism import Moore

    return NeuralAstar(mechanism=Moore(), **ARCHITECTURE)


def pad_official_inputs(
    maze: torch.Tensor,
    start_map: torch.Tensor,
    goal_map: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """Pad MPT grids to the official four-level U-Net stride with obstacles."""

    if maze.shape != start_map.shape or maze.shape != goal_map.shape:
        raise ValueError("maze, start_map, and goal_map must have identical shapes")
    if maze.ndim != 4 or maze.shape[1] != 1:
        raise ValueError(f"official Neural A* inputs must be (B,1,H,W), got {maze.shape}")
    height, width = (int(maze.shape[-2]), int(maze.shape[-1]))
    pad_height = (-height) % ENCODER_STRIDE
    pad_width = (-width) % ENCODER_STRIDE
    padding = (0, pad_width, 0, pad_height)
    return (
        F.pad(maze, padding, value=0.0),
        F.pad(start_map, padding, value=0.0),
        F.pad(goal_map, padding, value=0.0),
        (height, width),
    )


def forward_official_model(model, maze, start_map, goal_map):
    """Run the official model and crop stride padding from all grid outputs."""

    padded_maze, padded_start, padded_goal, shape = pad_official_inputs(
        maze, start_map, goal_map
    )
    histories, paths, costs = model(padded_maze, padded_start, padded_goal)
    height, width = shape
    return (
        histories[..., :height, :width],
        paths[..., :height, :width],
        costs[..., :height, :width],
    )


def _checkpoint_state(checkpoint: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    for key in ("best_state_dict", "model_state_dict", "model"):
        state = checkpoint.get(key)
        if isinstance(state, dict) and state:
            if all(name.startswith("module.") for name in state):
                return {name[len("module.") :]: value for name, value in state.items()}
            return state
    raise ValueError(
        "Neural A* checkpoint must contain best_state_dict, model_state_dict, or model"
    )


def load_neural_astar(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    device: Optional[str] = None,
):
    checkpoint_path = Path(checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"MPT-trained Neural A* checkpoint is missing: {checkpoint_path}"
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)
    key = (str(checkpoint_path), str(torch_device))
    if key not in _MODEL_CACHE:
        model = build_official_model().to(torch_device)
        payload = torch.load(checkpoint_path, map_location=torch_device, weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError("Neural A* checkpoint payload must be a dictionary")
        model.load_state_dict(_checkpoint_state(payload), strict=True)
        model.eval()
        _MODEL_CACHE[key] = (model, payload, torch_device)
    return _MODEL_CACHE[key]


def plan_neural_astar(
    task,
    *,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Plan with learned costs and the official differentiable A* search."""

    started = perf_counter()
    try:
        maze, start_map, goal_map = task_to_maps(task)
    except ValueError as exc:
        if not str(exc).startswith("start/goal must be traversable"):
            raise
        return dict(found=False, path=None, expansions=0, failure_reason="occupied_endpoint",
                    input="binary_partial_observation_grid",
                    setup_time_ms=(perf_counter() - started) * 1000, query_time_ms=0.0)
    from scipy.ndimage import label

    components, _ = label(maze[0, 0], structure=np.ones((3, 3)))
    start_cell = tuple(np.argwhere(start_map[0, 0])[0])
    goal_cell = tuple(np.argwhere(goal_map[0, 0])[0])
    setup_ms = (perf_counter() - started) * 1000
    if components[start_cell] != components[goal_cell]:
        return dict(found=False, path=None, expansions=0, failure_reason="disconnected_grid",
                    input="binary_partial_observation_grid", setup_time_ms=setup_ms, query_time_ms=0.0)
    model, payload, torch_device = load_neural_astar(checkpoint, device)
    started = perf_counter()
    maze_t = torch.from_numpy(maze).to(torch_device)
    start_t = torch.from_numpy(start_map).to(torch_device)
    goal_t = torch.from_numpy(goal_map).to(torch_device)
    with torch.no_grad():
        histories, path_maps, _ = forward_official_model(
            model, maze_t, start_t, goal_t
        )

    path_map = path_maps[0, 0].detach().cpu().numpy()
    visited = float(histories[0, 0].sum().detach().cpu())
    finite = np.isfinite(visited) and np.isfinite(path_map).all()
    path = (path_map_to_world((path_map > 0.5) & (maze[0, 0] > 0.5), start_cell, goal_cell)
            if finite else np.empty((0, 2)))
    expansions = int(visited) if finite else None
    timing = dict(setup_time_ms=setup_ms, query_time_ms=(perf_counter() - started) * 1000)
    if path.shape[0] < 2:
        return {
            "found": False,
            "path": None,
            "curvature": None,
            "expansions": expansions,
            "failure_reason": "official_neural_astar_no_path" if finite else "nonfinite_search",
            "input": "binary_partial_observation_grid",
            "checkpoint": str(Path(checkpoint)),
            **timing,
        }

    # The grid planner addresses cell centers. Restore the exact task endpoints
    # without adding smoothing or inventing a yaw-aware post-processor.
    path[0] = np.asarray(task.start[:2], dtype=np.float32)
    path[-1] = np.asarray(task.goal[:2], dtype=np.float32)
    return {
        "found": True,
        "path": path,
        "curvature": None,
        "expansions": expansions,
        "failure_reason": None,
        "input": "binary_partial_observation_grid",
        "checkpoint": str(Path(checkpoint)),
        "checkpoint_epoch": payload.get("epoch"),
        "official_source_commit": "ff7ef1684facb451662e942aaa4978432a1cbead",
        **timing,
    }


def plan_neural_astar_spline(task, *, checkpoint, device=None):
    return fit_neural_astar_path(task, plan_neural_astar(task, checkpoint=checkpoint, device=device))


def fit_neural_astar_path(task, raw):
    from baselines.visible_spline import endpoint_turn_seed, postprocess_path

    return postprocess_path(
        task, raw, seeds=lambda path, safe: endpoint_turn_seed(path, task.start, task.goal, safe),
        curvature_weights=(0.35, 3.0, 24.0, 160.0),
    )
