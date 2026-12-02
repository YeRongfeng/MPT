import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Dataset

from posterior_pipeline import (
    Stage1EpochDataset,
    _persistent_loader_options,
    default_model_args,
    frozen_stage1_environment_split,
    stage1_endpoint_curvature_auxiliary,
    stage2_environment_selection,
)
from map_config import CANONICAL_MAP_CONFIG, SAFETY_COST_CONFIG


class _MaskSeedProbeDataset(Dataset):
    def __init__(self):
        self.mask_seed = -1

    def __len__(self):
        return 2

    def __getitem__(self, index):
        del index
        return self.mask_seed


class Stage1TrainingProtocolTests(unittest.TestCase):
    def test_persistent_worker_observes_stage1_epoch_mask_seed(self):
        dataset = Stage1EpochDataset(
            _MaskSeedProbeDataset(),
            base_mask_seed=20260821,
        )
        loader = DataLoader(
            dataset,
            batch_size=2,
            num_workers=1,
            **_persistent_loader_options(1),
        )
        try:
            dataset.set_epoch(3)
            epoch_three = next(iter(loader))
            dataset.set_epoch(7)
            epoch_seven = next(iter(loader))
        finally:
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()
        self.assertTrue(torch.equal(epoch_three, torch.full((2,), 20260824)))
        self.assertTrue(torch.equal(epoch_seven, torch.full((2,), 20260828)))

    def test_zero_worker_loader_does_not_enable_persistence(self):
        self.assertEqual(_persistent_loader_options(0), {})

    def test_canonical_raster_preserves_resolution_and_sets_model_scale(self):
        self.assertEqual(CANONICAL_MAP_CONFIG.map_shape, (120, 120))
        self.assertEqual(CANONICAL_MAP_CONFIG.bounds, (-12.0, 12.0, -12.0, 12.0))
        self.assertAlmostEqual(CANONICAL_MAP_CONFIG.resolution, 0.2)
        self.assertAlmostEqual(
            default_model_args()["coordinate_scale"],
            CANONICAL_MAP_CONFIG.half_extent,
        )

    def test_split_is_disjoint_and_deterministic(self):
        environments = [f"env{index:06d}" for index in range(100)]
        first = frozen_stage1_environment_split(
            environments,
            seed=20260802,
            train_count=80,
            validation_count=20,
        )
        second = frozen_stage1_environment_split(
            reversed(environments),
            seed=20260802,
            train_count=80,
            validation_count=20,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first["train"]), 80)
        self.assertEqual(len(first["validation"]), 20)
        self.assertFalse(set(first["train"]) & set(first["validation"]))
        self.assertFalse(first["unused"])

    def test_split_rejects_oversubscription(self):
        with self.assertRaisesRegex(ValueError, "101/100"):
            frozen_stage1_environment_split(
                [f"env{index:06d}" for index in range(100)],
                seed=20260802,
                train_count=81,
                validation_count=20,
            )

    def test_stage2_inherits_combined_stage1_environment_split(self):
        environments = [f"domain_env{index:06d}" for index in range(300)]
        stored_split = {
            "semantic_version": "stage1_physical_environment_disjoint_v1",
            "seed": 20260821,
            "train": environments[:240],
            "validation": environments[240:],
            "unused": [],
        }
        args = SimpleNamespace(
            dataFolder="data/combined",
            stage2_validation_data="data/combined",
            stage2_validation_split="val",
            stage2_train_environments=240,
            stage2_validation_environments=60,
            stage2_split_seed=20260821,
        )
        with patch(
            "posterior_pipeline.discover_environments",
            side_effect=[environments, environments],
        ):
            result = stage2_environment_selection(
                args, {"stage1_environment_split": stored_split}
            )
        self.assertEqual(
            result["semantic_version"],
            "stage2_inherited_stage1_environment_split_v1",
        )
        self.assertEqual(result["train"], stored_split["train"])
        self.assertEqual(result["validation"], stored_split["validation"])
        self.assertFalse(set(result["train"]) & set(result["validation"]))

    def test_curvature_auxiliary_penalizes_only_relative_excess(self):
        class DummyModel:
            def audit_trajectory_state_curvature(
                self, state, start_condition, goal_condition
            ):
                curvature = torch.zeros(
                    state.shape[0], 1001, dtype=state.dtype
                )
                curvature[:, 500] = SAFETY_COST_CONFIG.curvature_limit * (
                    1.0 + torch.relu(state[:, 0, 0])
                )
                return curvature

        state = torch.zeros(2, 22, 2, requires_grad=True)
        with torch.no_grad():
            state[1, 0, 0] = 1.0
        condition = torch.zeros(2, 4)
        loss, pass_rate, curvature = stage1_endpoint_curvature_auxiliary(
            DummyModel(),
            state,
            condition,
            condition,
            tail_ratio=0.01,
        )
        self.assertEqual(curvature.shape, (2, 1001))
        self.assertAlmostEqual(float(pass_rate), 0.5)
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(state.grad).all()))
        self.assertGreater(float(state.grad[1, 0, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
