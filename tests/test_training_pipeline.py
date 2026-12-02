"""Training and migration tests against the editable package."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from path_meanflow.geometry.target_fit import ConstrainedTargetCache, RejectedTarget, collate_admitted_targets
from path_meanflow.models.transformer import PathMeanFlowTransformer
from path_meanflow.training.checkpoints import load_checkpoint, model_from_checkpoint, save_checkpoint
from path_meanflow.training.config import load_training_config
from path_meanflow.training.dataset import ForestDataset
from path_meanflow.training.stage1_flow import stage1_step
from path_meanflow.training.stage2_mgda import stage2_step


STAGE1 = Path("configs/train/stage1_forest.yaml")
STAGE2 = Path("configs/train/stage2_forest_mgda.yaml")
RELEASES = [Path("data/releases") / name for name in (
    "forest_stage2_main.pth", "forest_stage2_balanced.pth", "forest_stage2_strict_curv.pth",
    "forest_stage1_prior.pth", "baseline_pcseg_v3_u11700.pth",
    "baseline_clean_s2_u7200.pth", "baseline_hist_s2_50k.pth",
)]


def test_training_yaml():
    first = load_training_config(STAGE1, "stage1", {"max_contexts": 16})
    second = load_training_config(STAGE2, "stage2", {"max_updates": 3})
    assert first.dataset.root == second.dataset.root == Path("data/datasets/forest_20m_pcseg")
    assert (first.extra_obstacles, first.epochs, first.max_contexts) == ("safe_off_route", 20, 16)
    assert (second.extra_obstacles, second.mgda_normalize, second.curvature_limit, second.max_updates) == (
        "corridor_dynamic", True, 1.6, 3,
    )
    with pytest.raises(ValueError, match="normalized MGDA"):
        load_training_config(STAGE2, "stage2", {"mgda_normalize": False})


@pytest.mark.parametrize("path", RELEASES, ids=lambda path: path.stem)
def test_published_checkpoints_load_strict_and_read_only(path):
    stamp = (path.stat().st_mtime_ns, path.stat().st_size)
    metadata = load_checkpoint(path)
    model = model_from_checkpoint(metadata, "cpu")
    assert model.state_dict().keys() == metadata["model_state_dict"].keys()
    assert metadata["domain"] == "forest"
    assert metadata["representation_semantic_version"] == "boundary_constrained_path_44d"
    assert metadata["canonicalization_semantics"] == "task_aligned_padded_raster"
    if path.name.startswith("forest"):
        assert metadata["observation"] == "uav_survey"
    assert stamp == (path.stat().st_mtime_ns, path.stat().st_size)


def test_real_stage1_and_stage2_steps(tmp_path):
    config = load_training_config(STAGE1, "stage1")
    dataset = ForestDataset(config.dataset.root, "train", extra_obstacles=config.extra_obstacles,
                            p_mask=config.p_mask, mask_seed=config.mask_seed, with_stability=False,
                            target_cache=ConstrainedTargetCache(tmp_path / "targets"), environments=["env000000"])
    item = dataset[0]
    assert not isinstance(item, RejectedTarget)
    batch = collate_admitted_targets([item])
    args = config.model | dict(d_model=64, d_inner=128, n_heads=4, n_layers=1)
    torch.manual_seed(22)
    model = PathMeanFlowTransformer(**args)
    previous = model.main_pred[-1].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    metrics = stage1_step(model, batch, optimizer, "cpu", **config.objective)
    assert np.isfinite(list(metrics.values())).all() and metrics["gradient_norm"] > 0
    assert not torch.equal(previous, model.main_pred[-1].weight)
    path = tmp_path / "stage1.pth"
    save_checkpoint(path, model, args, stage="stage1", observation="uav_survey", extra_obstacles="safe_off_route")
    raw = torch.load(path, weights_only=False)
    assert raw["domain"] == "forest" and raw["observation"] == "uav_survey"
    assert "data_protocol" not in raw and "mask_source" not in raw

    conditions = ForestDataset(config.dataset.root, "val", extra_obstacles="corridor_dynamic",
                               p_mask=1., mask_seed=config.mask_seed, environments=["env000000"])
    batch = next(iter(DataLoader(conditions, batch_size=2)))
    previous = model.main_pred[-1].weight.detach().clone()
    metrics = stage2_step(model, batch, torch.optim.SGD(model.parameters(), lr=1e-3), "cpu",
                          sources_per_context=2, source_generator=torch.Generator().manual_seed(439),
                          curvature_limit=1.6)
    assert np.isfinite([value for value in metrics.values() if isinstance(value, float)]).all()
    assert metrics["gradient_norm"] > 0
    assert not torch.equal(previous, model.main_pred[-1].weight)
