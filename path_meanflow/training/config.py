"""Typed training recipe loaded from the project's YAML files."""

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path

import yaml

from path_meanflow.config import DEFAULT_TARGET_CACHE


@dataclass(frozen=True)
class DatasetConfig:
    root: Path
    train_split: str
    validation_split: str


@dataclass(frozen=True)
class TrainingConfig:
    dataset: DatasetConfig
    output: Path
    domain: str
    observation: str
    extra_obstacles: str
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    mask_seed: int
    p_mask: float
    device: str = "cuda"
    max_contexts: int | None = None
    num_workers: int = 0

    def as_metadata(self):
        values = asdict(self)
        values["dataset"]["root"] = str(self.dataset.root)
        values["output"] = str(self.output)
        if "target_cache" in values:
            values["target_cache"] = str(self.target_cache)
        if "prior_checkpoint" in values:
            values["prior_checkpoint"] = str(values["prior_checkpoint"])
        if values.get("resume_checkpoint") is None:
            values.pop("resume_checkpoint", None)
        else:
            values["resume_checkpoint"] = str(values["resume_checkpoint"])
        if values.get("optimizer_milestone_updates") is None:
            values.pop("optimizer_milestone_updates", None)
        return values


@dataclass(frozen=True)
class Stage1Config(TrainingConfig):
    model: dict | None = None
    objective: dict | None = None
    validation_extra_obstacles: str = "corridor_dynamic"
    target_cache: Path = DEFAULT_TARGET_CACHE


@dataclass(frozen=True)
class Stage2Config(TrainingConfig):
    prior_checkpoint: Path | None = None
    resume_checkpoint: Path | None = None
    mgda_normalize: bool = True
    curvature_limit: float = 1.6
    max_updates: int = 10_000
    sources_per_context: int = 4
    validation_contexts: int = 100
    validation_sources: int = 16
    eval_every_updates: int = 100
    max_regression_rate: float = 0.05
    grad_clip_norm: float = 1.0
    curvature_safe_limit: float | None = None
    curvature_softplus_beta: float | None = None
    curvature_num_points: int | None = None
    counterfactual_pairing: bool = False
    counterfactual_pairs_per_batch: int | None = None
    counterfactual_extra_clutter_prob: float = 0.5
    allow_stage2_warmstart: bool = False
    milestone_updates: tuple[int, ...] = ()
    optimizer_milestone_updates: tuple[int, ...] | None = None


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return values


def load_training_config(path, stage, overrides=None):
    path = Path(path)
    values = read_yaml(path)
    if values.pop("stage") != stage:
        raise ValueError(f"{path} does not describe {stage}")
    dataset_reference = values.pop("dataset_config")
    dataset = read_yaml(path.parent / dataset_reference)
    # These entries document the final holdout and are outside the training recipe.
    dataset.pop("heldout_test_root", None)
    dataset.pop("heldout_test_split", None)
    dataset["root"] = Path(dataset["root"])
    if (dataset.pop("domain") != "forest" or dataset["train_split"] != "train"
            or dataset["validation_split"] != "val"):
        raise ValueError("Expected a forest development train/val dataset")
    values["dataset"] = DatasetConfig(**dataset)
    values.update(overrides or {})
    for name in ("milestone_updates", "optimizer_milestone_updates"):
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    for name in ("output", "prior_checkpoint", "resume_checkpoint", "target_cache"):
        if values.get(name) is not None:
            values[name] = Path(values[name])
    kind = {"stage1": Stage1Config, "stage2": Stage2Config}[stage]
    unknown = set(values) - {field.name for field in fields(kind)}
    if unknown:
        raise ValueError(f"Unknown configuration fields: {', '.join(sorted(unknown))}")
    config = kind(**values)
    expected = "safe_off_route" if stage == "stage1" else "corridor_dynamic"
    if config.domain != "forest" or config.observation != "uav_survey":
        raise ValueError("Expected forest terrain and UAV survey observation")
    if config.extra_obstacles not in ("none", expected):
        raise ValueError(f"{stage} extra_obstacles must be none or {expected}")
    counts = ["epochs", "batch_size", "max_contexts"]
    if stage == "stage1":
        if not config.model or config.objective is None:
            raise ValueError("Stage 1 requires model and objective settings")
        if config.validation_extra_obstacles not in ("none", "corridor_dynamic"):
            raise ValueError("Stage 1 validation uses endpoint-only survey settings")
    else:
        if config.prior_checkpoint is None or config.mgda_normalize is not True:
            raise ValueError("Stage 2 requires a prior checkpoint and normalized MGDA")
        counts += ["max_updates", "sources_per_context", "validation_contexts", "validation_sources",
                   "eval_every_updates"]
        if not all(math.isfinite(x) and x > 0 for x in (config.curvature_limit, config.grad_clip_norm)):
            raise ValueError("Stage 2 curvature limit and gradient norm must be positive")
        for name in ("curvature_safe_limit", "curvature_softplus_beta"):
            value = getattr(config, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive")
        points = config.curvature_num_points
        if points is not None and (type(points) is not int or points < 4):
            raise ValueError("curvature_num_points must be an integer of at least four")
        if not 0 <= config.counterfactual_extra_clutter_prob <= 1:
            raise ValueError("counterfactual_extra_clutter_prob must be in [0, 1]")
        if any(type(update) is not int or update <= 0 for update in config.milestone_updates):
            raise ValueError("milestone_updates must contain positive integers")
        if config.optimizer_milestone_updates is not None and any(
            update not in config.milestone_updates for update in config.optimizer_milestone_updates
        ):
            raise ValueError("optimizer_milestone_updates must be listed in milestone_updates")
        if not 0 <= config.max_regression_rate <= 1:
            raise ValueError("Stage 2 max_regression_rate must be in [0, 1]")
    for name in counts:
        count = getattr(config, name)
        if name == "max_contexts" and count is None:
            continue
        if type(count) is not int or count <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if stage == "stage2" and config.counterfactual_pairing:
        pairs = config.counterfactual_pairs_per_batch
        if pairs is not None and (type(pairs) is not int or not 1 <= pairs <= config.batch_size):
            raise ValueError("counterfactual_pairs_per_batch must be between 1 and batch_size")
    if type(config.num_workers) is not int or config.num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0 or not 0 <= config.p_mask <= 1:
        raise ValueError("Expected a positive learning rate and p_mask in [0, 1]")
    return config
