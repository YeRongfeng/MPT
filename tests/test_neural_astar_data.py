import pickle
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import torch

from baselines.neural_astar_data import (
    MOORE_ACTIONS,
    moore_labels,
    path_map_to_world,
)
from baselines.neural_astar import (
    _checkpoint_state,
    build_official_model,
    pad_official_inputs,
    prepare_official_runtime,
)
from baselines.evaluate import _checkpoint_environment_names
from baselines.common import load_environment
from path_meanflow.physics.stability_map import STABILITY_MAP_SEMANTIC_VERSION
from baselines.train_neural_astar import (
    _dilate_optimal_trajectory,
    balanced_environment_subset,
    frozen_stage1_environment_split,
    MPTNeuralAstarDataset,
)


def test_moore_labels_use_official_action_layout_and_skip_walls():
    maze = np.ones((1, 5, 5), dtype=np.float32)
    maze[0, 2, 2] = 0.0
    policies, distances = moore_labels(maze, (0, 4))

    assert policies.shape == (1, 8, 1, 5, 5)
    assert distances.shape == (1, 1, 5, 5)
    assert distances[0, 0, 2, 2] == -1.0
    assert distances[0, 0, 0, 0] == 4.0
    assert policies[:, :, :, 2, 2].sum() == 0.0


def test_vectorized_moore_policy_matches_official_action_priority():
    actions = MOORE_ACTIONS
    maze = np.ones((1, 9, 9), dtype=np.float32)
    maze[0, 2:7, 4] = 0.0
    maze[0, 5, 4] = 1.0
    policies, distances = moore_labels(maze, (8, 8))
    reference_distances = np.full((9, 9), -1.0, dtype=np.float32)
    reference_distances[8, 8] = 0.0
    queue = deque([(8, 8)])
    while queue:
        row, col = queue.popleft()
        for drow, dcol in actions:
            nr, nc = row + drow, col + dcol
            if (
                0 <= nr < 9
                and 0 <= nc < 9
                and maze[0, nr, nc] != 0
                and reference_distances[nr, nc] < 0
            ):
                reference_distances[nr, nc] = reference_distances[row, col] + 1
                queue.append((nr, nc))
    reference = np.zeros_like(policies)
    for row in range(9):
        for col in range(9):
            if maze[0, row, col] == 0 or distances[0, 0, row, col] <= 0:
                continue
            for action, (drow, dcol) in enumerate(actions):
                nr, nc = row + drow, col + dcol
                if (
                    0 <= nr < 9
                    and 0 <= nc < 9
                    and distances[0, 0, nr, nc]
                    == distances[0, 0, row, col] - 1
                ):
                    reference[0, action, 0, row, col] = 1.0
                    break

    np.testing.assert_array_equal(distances[0, 0], reference_distances)
    np.testing.assert_array_equal(policies, reference)


def test_path_map_to_world_recovers_diagonal_path():
    path_map = np.zeros((5, 5), dtype=np.float32)
    for i in range(5):
        path_map[i, i] = 1.0
    path = path_map_to_world(path_map, (0, 0), (4, 4))

    assert path.shape == (5, 2)
    np.testing.assert_allclose(path[0], (-9.9, -9.9), atol=1e-6)
    np.testing.assert_allclose(path[-1], (-9.1, -9.1), atol=1e-6)


def test_official_runtime_builds_pinned_model():
    prepare_official_runtime()
    model = build_official_model()

    assert model.encoder_input == "m+"
    assert sum(parameter.numel() for parameter in model.parameters()) == 23_343_786


def test_checkpoint_state_accepts_official_and_rejects_untrained_payload():
    state = {"module.encoder.weight": torch.ones(1)}
    assert set(_checkpoint_state({"best_state_dict": state})) == {"encoder.weight"}
    try:
        _checkpoint_state({"epoch": 0})
    except ValueError as error:
        assert "must contain" in str(error)
    else:
        raise AssertionError("checkpoint without model weights must fail")


def test_balanced_environment_subset_is_deterministic_and_domain_balanced():
    environments = [
        f"{domain}_env{index:06d}"
        for domain in ("dataset1", "desert", "forest")
        for index in range(10)
    ]
    first = balanced_environment_subset(environments, 8, seed=20260821)
    second = balanced_environment_subset(environments, 8, seed=20260821)

    assert first == second
    counts = {
        domain: sum(name.startswith(f"{domain}_") for name in first)
        for domain in ("dataset1", "desert", "forest")
    }
    assert sorted(counts.values()) == [2, 3, 3]


def test_official_dilation_preserves_batch_one_shape():
    prepare_official_runtime()
    from planning_experiment.utils.mechanism import Moore

    optimal = torch.zeros((1, 1, 5, 5), dtype=torch.float32)
    optimal[0, 0, 2, 2] = 1.0
    maze = torch.ones_like(optimal)
    dilated = _dilate_optimal_trajectory(optimal, maze, Moore())

    assert dilated.shape == optimal.shape
    assert dilated.sum().item() == 8.0


def test_official_input_padding_keeps_coordinates_and_blocks_padding():
    maze = torch.ones((1, 1, 100, 100), dtype=torch.float32)
    start = torch.zeros_like(maze)
    goal = torch.zeros_like(maze)
    start[0, 0, 4, 7] = 1.0
    goal[0, 0, 96, 91] = 1.0

    padded_maze, padded_start, padded_goal, shape = pad_official_inputs(
        maze, start, goal
    )

    assert shape == (100, 100)
    assert padded_maze.shape == (1, 1, 112, 112)
    assert padded_start[0, 0, 4, 7] == 1.0
    assert padded_goal[0, 0, 96, 91] == 1.0
    assert padded_maze[..., 100:, :].sum() == 0.0
    assert padded_maze[..., :, 100:].sum() == 0.0


def test_frozen_environment_split_is_deterministic_and_disjoint():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        names = [f"domain_env{index:06d}" for index in range(6)]
        for split in ("train", "val"):
            for name in names:
                (root / split / name).mkdir(parents=True)
        first = frozen_stage1_environment_split(
            root, seed=17, train_count=4, validation_count=2
        )
        second = frozen_stage1_environment_split(
            root, seed=17, train_count=4, validation_count=2
        )

    assert first == second
    assert len(first["train"]) == 4
    assert len(first["validation"]) == 2
    assert not set(first["train"]) & set(first["validation"])


def test_online_dataset_uses_physical_frame_and_epoch_varying_uav_mask():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        environment = "dataset1_env000000"
        env_dir = root / "train" / environment
        env_dir.mkdir(parents=True)
        map_payload = {
            "tensor": np.zeros((100, 100, 4), dtype=np.float32),
            "bounds": (-10.0, 10.0, -10.0, 10.0),
            "resolution": 0.2,
        }
        trajectory = np.column_stack(
            (
                np.linspace(-6.0, 6.0, 100, dtype=np.float32),
                np.linspace(-2.0, 3.0, 100, dtype=np.float32),
                np.zeros(100, dtype=np.float32),
            )
        )
        with (env_dir / "map.p").open("wb") as handle:
            pickle.dump(map_payload, handle)
        with (env_dir / "path_0.p").open("wb") as handle:
            pickle.dump({"path": trajectory}, handle)

        dataset = MPTNeuralAstarDataset(
            root,
            "train",
            environments=[environment],
            task_count=1,
            seed=20260821,
            mask_seed=20260821,
            p_mask=1.0,
        )
        dataset.set_epoch(0)
        maze0, start0, goal0, _policies0, distances0 = dataset[0]
        dataset.set_epoch(1)
        maze1, start1, goal1, _policies1, distances1 = dataset[0]

    assert tuple(start0[0].nonzero()[0].tolist()) == (40, 20)
    assert tuple(goal0[0].nonzero()[0].tolist()) == (65, 80)
    assert torch.equal(start0, start1)
    assert torch.equal(goal0, goal1)
    assert not torch.equal(maze0, maze1)
    assert distances0[0, 40, 20] >= 0
    assert distances1[0, 40, 20] >= 0


def test_checkpoint_environment_names_preserve_frozen_order():
    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "checkpoint.pth"
        torch.save(
            {
                "environment_split": {
                    "train": ["env2"],
                    "validation": ["env3", "env1"],
                }
            },
            checkpoint,
        )
        selected = _checkpoint_environment_names(
            checkpoint,
            "validation",
            ["env1", "env2", "env3"],
        )

    assert selected == ["env3", "env1"]


def test_load_environment_prefers_baseline_stability_cache():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        env_dir = root / "val" / "desert_env000001"
        cache_root = root / "baseline_cache"
        env_dir.mkdir(parents=True)
        cache_root.mkdir()
        with (env_dir / "map.p").open("wb") as handle:
            pickle.dump(
                {"tensor": np.zeros((100, 100, 4), dtype=np.float32)},
                handle,
            )
        expected = np.full((100, 100, 36), 0.75, dtype=np.float32)
        np.savez_compressed(
            cache_root / "desert_env000001.npz",
            cost_map=expected, semantic_version=STABILITY_MAP_SEMANTIC_VERSION,
        )

        loaded = load_environment(env_dir, stability_map_root=cache_root)

    np.testing.assert_array_equal(loaded["cost_map"], expected)
