"""Train the three controlled baselines on the forest development split."""

from path_meanflow.config import DEFAULT_SEED
import argparse
import json
from pathlib import Path
from shutil import copyfile
from time import monotonic

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from baselines.neural_baselines import (
    CHECKPOINT_DIR, DDPM_STEPS, METHODS, DeterministicSplineRegressor,
    cosine_alpha_bar, sample_states,
)
from path_meanflow.geometry.poses import normalize_poses
from path_meanflow.geometry.target_fit import ConstrainedTargetCache, TARGET_SEMANTICS, collate_admitted_targets
from path_meanflow.models.transformer import PathMeanFlowTransformer
from path_meanflow.training.checkpoints import load_checkpoint, save_checkpoint
from path_meanflow.training.config import load_training_config
from path_meanflow.training.dataset import ForestDataset, trajectory_is_allowed, validation_indices
from path_meanflow.training.stage1_flow import stage1_endpoint_curvature_auxiliary, validate_stage1
from path_meanflow.training.stage2_mgda import _admit_stage2_mask_batch, stage2_step
from path_meanflow.training.stage2_validation import validate_stage2, validation_is_admissible, validation_key

WORK = Path("runs/val_baselines")
DET = "det_spline_reg"
STAGE1_WEIGHTS = {
    DET: "det_spline_stage1.pth",
    "cfm_ode": METHODS["cfm_ode_nfe20"][1],
    "spline_ddim_guidance": METHODS["spline_ddim_guidance"][1],
}


def stage1_loss(model, batch, device, family, objective, generator, alpha_bar):
    image = batch["map"].to(device, non_blocking=True)
    target = batch["path_coordinates"].to(device, non_blocking=True)
    start, goal = normalize_poses(batch["start_pose"], batch["goal_pose"], model.coordinate_scale, device)
    count = len(target)
    if family == DET:
        t, r = target.new_ones(count), target.new_zeros(count)
        state, label = torch.zeros_like(target), target
    else:
        noise = torch.randn(target.shape, device=device, generator=generator)
        if family == "cfm_ode":
            t = torch.rand(count, device=device, generator=generator)
            state = torch.lerp(target, noise, t[:, None, None])
            label = noise - target
        else:
            step = torch.randint(1, DDPM_STEPS + 1, (count,), device=device, generator=generator)
            t = step.float() / DDPM_STEPS
            alpha = alpha_bar[step, None, None]
            state = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
            label = noise
        r = t
    prediction, features = model(image, state, t, r, start, goal, return_features=True)
    controls = model.decode_path_coordinates(target, start, goal)
    location = model.location_conditioner.expert_loss(features["location_logits"], controls)
    mse = F.mse_loss(prediction, label)
    loss = mse + objective["location_weight"] * location
    metrics = dict(mse=mse.detach(), location=location.detach())
    if family == DET:
        penalty, passed, _ = stage1_endpoint_curvature_auxiliary(
            model, prediction, start, goal, tail_ratio=objective["endpoint_curvature_tail_ratio"],
        )
        loss = loss + objective["endpoint_curvature_weight"] * penalty
        metrics.update(curvature_aux=penalty.detach(), curvature_pass_rate=passed)
    return loss, metrics


@torch.no_grad()
def validate_generator(model, loader, device, family, seed):
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    attempts = failures = finite_count = 0
    for batch in loader:
        start, goal = normalize_poses(batch["start_pose"], batch["goal_pose"], model.coordinate_scale, device)
        source = torch.randn(len(start), model.num_edges, 2, generator=generator).to(device)
        state = sample_states(model, batch["map"].to(device), start, goal, source, family=family, nfe=20)
        paths = model.evaluate_trajectory_state(state, start, goal)["position"]
        finite = paths.isfinite().flatten(1).all(1).cpu()
        for path, mask, connected, valid in zip(
            paths.cpu().numpy(), batch["mask"].numpy(), batch["config_space_connected"], finite,
        ):
            finite_count += int(valid)
            failures += int(not valid or not connected or not trajectory_is_allowed(path, mask))
            attempts += 1
    return dict(contexts=attempts, failures=failures, mask_failure_rate=failures / attempts, finite=finite_count)


def record_event(path, record, *, echo=True):
    line = json.dumps(record, allow_nan=False)
    with path.open("a") as handle:
        handle.write(line + "\n")
    if echo:
        print(line, flush=True)


def train_stage1(family, config, device, output):
    destination = CHECKPOINT_DIR / STAGE1_WEIGHTS[family]
    if destination.exists():
        saved = load_checkpoint(destination)
        if saved.get("baseline_family") != family or saved["epoch"] != config.epochs:
            raise ValueError(f"Unexpected checkpoint at {destination}")
        return

    started = monotonic()
    train = ForestDataset(
        config.dataset.root, config.dataset.train_split, extra_obstacles=config.extra_obstacles,
        p_mask=config.p_mask, mask_seed=config.mask_seed, with_stability=False,
        target_cache=ConstrainedTargetCache(config.target_cache / config.dataset.train_split),
    )
    validation = ForestDataset(
        config.dataset.root, config.dataset.validation_split, extra_obstacles=config.validation_extra_obstacles,
        p_mask=config.p_mask, mask_seed=config.mask_seed, with_stability=False,
    )
    generator = torch.Generator(device=device)
    shuffle = torch.Generator()
    workers = dict(num_workers=config.num_workers, pin_memory=device.type == "cuda")
    if config.num_workers:
        workers.update(multiprocessing_context="spawn", persistent_workers=True)
    train_loader = DataLoader(train, batch_size=config.batch_size, shuffle=True,
                              generator=shuffle, collate_fn=collate_admitted_targets, **workers)
    val_loader = DataLoader(validation, batch_size=config.batch_size, **workers)
    constructor = DeterministicSplineRegressor if family == DET else PathMeanFlowTransformer
    model = constructor(**config.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    alpha_bar = cosine_alpha_bar(device) if family == "spline_ddim_guidance" else None
    split = {"train": list(train.environments), "validation": list(validation.environments)}
    last = output / "last.pth"
    updates = start_epoch = 0
    elapsed = 0.0
    if last.exists():
        saved = load_checkpoint(last)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        updates, start_epoch = saved["global_update"], saved["epoch"]
        elapsed = saved["metrics"]["wall_seconds"]
        del saved
    print(f"{family}: {len(train)} train paths / {len(validation)} val requests, starting at epoch {start_epoch + 1}",
          flush=True)
    for epoch in range(start_epoch + 1, config.epochs + 1):
        train.mask_epoch.fill_(epoch - 1)
        shuffle.manual_seed(config.seed + epoch)
        generator.manual_seed(config.seed + epoch)
        torch.manual_seed(config.seed + epoch)
        model.train()
        sums, reasons = {}, {}
        attempted = admitted = 0
        for batch in train_loader:
            admission = batch.pop("_target_admission")
            attempted += admission["attempted"]
            count = admission["used"]
            for reason, value in admission["reasons"].items():
                reasons[reason] = reasons.get(reason, 0) + value
            if not count:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = stage1_loss(model, batch, device, family, config.objective, generator, alpha_bar)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            for key, value in dict(loss=loss.detach(), **metrics).items():
                sums[key] = sums.get(key, 0.0) + float(value) * count
            admitted += count
            updates += 1
            if updates == 1 or updates % 250 == 0:
                print(f"{family} epoch={epoch} update={updates} loss={float(loss.detach()):.5g}", flush=True)
        if not admitted:
            raise RuntimeError(f"{family} admitted no Stage 1 demonstrations")
        scores = None
        if family == DET:
            scores = validate_stage1(model, val_loader, device, config.seed)
        elif epoch in (1, config.epochs) or epoch % 5 == 0:
            scores = validate_generator(model, val_loader, device, family, config.seed)
        record = dict(epoch=epoch, updates=updates, attempted=attempted, admitted=admitted,
                      rejection_reasons=reasons, training={k: v / admitted for k, v in sums.items()},
                      validation=scores, wall_seconds=elapsed + monotonic() - started)
        metadata = dict(
            baseline_family=family, stage="stage1", epoch=epoch, global_update=updates,
            observation=config.observation, extra_obstacles=config.extra_obstacles,
            demo_target_semantics=TARGET_SEMANTICS, metrics=record,
            stage1_environment_split=split, training_config=config.as_metadata(),
        )
        save_checkpoint(last, model, config.model, optimizer_state_dict=optimizer.state_dict(), **metadata)
        record_event(output / "history.jsonl", record)
    if start_epoch == config.epochs:
        saved = load_checkpoint(last)
        metadata = {key: value for key, value in saved.items()
                    if key not in ("optimizer_state_dict", "model_state_dict", "model_args")}
    save_checkpoint(destination, model, config.model, **metadata)


def train_det_stage2(config, device, output):
    destination = CHECKPOINT_DIR / METHODS[DET][1]
    export_last = CHECKPOINT_DIR / "det_spline_stage2.pth"
    export_best = CHECKPOINT_DIR / "det_spline_stage2.pth"
    if destination.exists() and export_last.exists() and export_best.exists():
        return
    started = monotonic()
    prior_path = CHECKPOINT_DIR / STAGE1_WEIGHTS[DET]
    prior = load_checkpoint(prior_path)
    model_args = prior["model_args"]
    model = DeterministicSplineRegressor(**model_args).to(device)
    model.load_state_dict(prior["model_state_dict"])
    split = prior["stage1_environment_split"]
    del prior
    settings = dict(extra_obstacles=config.extra_obstacles, p_mask=config.p_mask, mask_seed=config.mask_seed)
    train = ForestDataset(config.dataset.root, config.dataset.train_split, environments=split["train"], **settings)
    val = ForestDataset(config.dataset.root, config.dataset.validation_split, environments=split["validation"], **settings)
    indices = validation_indices(val, config.validation_contexts, config.seed + 70_000)
    val_loader = DataLoader(Subset(val, indices), batch_size=config.batch_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    options = dict(sources_per_context=1, seed=config.seed + 90_000, curvature_limit=config.curvature_limit)
    source_generator = torch.Generator(device=device).manual_seed(config.seed + 80_000)
    last, best = output / "last.pth", output / "best.pth"
    epoch, batch_index, update, elapsed = 1, 0, 0, 0.0

    def save(path, scores):
        save_checkpoint(
            path, model, model_args, stage="stage2", baseline_family=DET, epoch=epoch, batch_index=batch_index,
            stage2_global_update=update, observation=config.observation, extra_obstacles=config.extra_obstacles,
            source_checkpoint=str(prior_path), training_config=config.as_metadata(), stage1_environment_split=split,
            fixed_validation_indices=indices, validation=scores, baseline_validation=baseline,
            paired_baseline=snapshot, wall_seconds=elapsed + monotonic() - started,
        )

    if last.exists():
        saved = load_checkpoint(last)
        model.load_state_dict(saved["model_state_dict"])
        epoch, batch_index, update, elapsed = (saved[key] for key in
                                              ("epoch", "batch_index", "stage2_global_update", "wall_seconds"))
        baseline, snapshot = saved["baseline_validation"], saved["paired_baseline"]
        del saved
    else:
        baseline, snapshot = validate_stage2(model, val_loader, device, **options, return_snapshot=True)
        save(best, baseline)
        record_event(output / "validation.jsonl", dict(update=0, validation=baseline, admissible=True))
    best_key = validation_key(load_checkpoint(best)["validation"])
    while update < config.max_updates and epoch <= config.epochs:
        train.epoch_variant = epoch
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(config.seed + 60_000 + epoch))
        order = order[batch_index * config.batch_size:].tolist()
        loader = DataLoader(Subset(train, order), batch_size=config.batch_size)
        for batch in loader:
            batch_index += 1
            admitted = _admit_stage2_mask_batch(batch)
            if admitted is None:
                continue
            metrics = stage2_step(
                model, admitted, optimizer, device, source_generator=source_generator,
                sources_per_context=1, curvature_limit=config.curvature_limit, grad_clip_norm=config.grad_clip_norm,
            )
            update += 1
            record_event(
                output / "updates.jsonl",
                dict(update=update, attempted=len(batch["map"]), admitted=len(admitted["map"]), **metrics),
                echo=update == 1 or update % config.eval_every_updates == 0,
            )
            if update % config.eval_every_updates == 0 or update == config.max_updates:
                scores = validate_stage2(model, val_loader, device, baseline_snapshot=snapshot, **options)
                admissible = validation_is_admissible(scores, config.max_regression_rate)
                if admissible and validation_key(scores) > best_key:
                    best_key = validation_key(scores)
                    save(best, scores)
                save(last, scores)
                record_event(output / "validation.jsonl", dict(update=update, validation=scores, admissible=admissible))
            if update == config.max_updates:
                break
        epoch += 1
        batch_index = 0
    if update != config.max_updates:
        raise RuntimeError(f"Stage 2 exhausted its epochs at update {update}")
    # Export step_10000 as the fixed-budget trained comparison even if the paired
    # regression screen keeps the Stage 1 model as its best admissible weights.
    for source, path in ((best, export_best), (last, export_last), (last, destination)):
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            copyfile(source, temporary)
            temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*STAGE1_WEIGHTS, "det_spline_reg_stage2"))
    args = parser.parse_args()
    output = WORK / args.method
    output.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    torch.manual_seed(DEFAULT_SEED)
    if args.method == "det_spline_reg_stage2":
        cfg = load_training_config("configs/train/stage2_forest_mgda.yaml", "stage2", dict(
            output=output, prior_checkpoint=CHECKPOINT_DIR / STAGE1_WEIGHTS[DET],
            sources_per_context=1, validation_sources=1, eval_every_updates=500,
        ))
        train_det_stage2(cfg, device, output)
    else:
        cfg = load_training_config("configs/train/stage1_forest.yaml", "stage1", dict(output=output))
        train_stage1(args.method, cfg, device, output)


if __name__ == "__main__":
    main()
