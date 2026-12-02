"""Read-only checks of the CA20 release and its separation from development."""

import os

import pytest

from apps.data_tools.audit_ca20_test_dataset import verify_release
from apps.data_tools.build_ca20_test_dataset import COUNT, DATA, DEV, PATHS, ROOT, read_json
from path_meanflow.training.config import load_training_config, read_yaml


def test_training_recipes_keep_the_development_split():
    config = read_yaml(ROOT / "configs/dataset/forest_pcseg.yaml")
    assert config["heldout_test_root"] == "data/datasets/forest_20m_pcseg_test"
    assert config["heldout_test_split"] == "test"
    for stage, filename in (("stage1", "stage1_forest.yaml"), ("stage2", "stage2_forest_mgda.yaml")):
        recipe = load_training_config(ROOT / "configs/train" / filename, stage)
        assert ROOT / recipe.dataset.root == DEV
        assert recipe.dataset.train_split == "train"
        assert recipe.dataset.validation_split == "val"


def test_ca20_frozen_dataset_integrity():
    if not DATA.is_dir():
        pytest.skip("CA20 holdout data is machine-local")
    link = DEV.with_name("forest_20m_pcseg_test")
    assert link.is_symlink()
    assert os.readlink(link) == f"../{DATA.name}"
    assert link.resolve() == DATA.resolve()
    entry = read_json(link.parent / "MANIFEST.json")["datasets"][link.name]
    manifest = read_json(link / "test_ca20_manifest.json")
    assert entry["environment_counts"] == {"test": COUNT}
    assert entry["task_counts"] == {"test": COUNT * PATHS}
    assert entry["minimum_distance_to_historical_val_ca20_m"] == manifest["minimum_distance_to_val_ca20_m"]
    assert entry["minimum_pairwise_distance_m"] == manifest["minimum_pairwise_distance_m"]
    summary = verify_release(link)
    assert (summary["environments"], summary["paths"]) == (COUNT, COUNT * PATHS)
    assert summary["nonfinite_environments"] == 0
    assert summary["clearance_conflicts"] == 0
