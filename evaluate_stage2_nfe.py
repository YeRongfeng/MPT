#!/usr/bin/env python3
"""Compare Stage 1 and Stage 2 checkpoints at fixed 1/2/5 NFE."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpt-mplconfig")
if "object" not in np.__dict__:
    np.object = object
if "bool" not in np.__dict__:
    np.bool = bool

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.append("/home/sdu/MPT/.venv/lib/python3.8/site-packages")

import torch
from torch.utils.data import DataLoader, Subset

from posterior_pipeline import (
    _direct_cost_paired_transition_metrics,
    evaluate_direct_cost_stage2,
    load_model,
    make_partial_dataset,
)


DEFAULT_STAGE1 = "data/path_meanflow_uav_canonical_mgda_sgd/stage1_best.pth"
DEFAULT_ENDPOINT = "data/path_meanflow_uav_canonical_mgda_sgd/stage2_best.pth"
DEFAULT_PMTA = (
    "data/path_meanflow_uav_canonical_pmta_random_interval_mgda_sgd/"
    "stage2_best.pth"
)
DEFAULT_OUTPUT = (
    "data/path_meanflow_uav_canonical_pmta_random_interval_mgda_sgd/"
    "nfe_evaluation.json"
)

PROTOCOL_KEYS = (
    "stage2_environment_split",
    "stage2_validation_data",
    "stage2_validation_split",
    "fixed_validation_indices",
    "mask_seed",
    "p_mask",
    "vehicle_radius_meters",
    "input_mask_semantics",
    "representation_semantic_version",
)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-checkpoint", default=DEFAULT_STAGE1)
    parser.add_argument("--endpoint-checkpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--pmta-checkpoint", default=DEFAULT_PMTA)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--nfe", nargs="+", type=int, default=[1, 2, 5])
    parser.add_argument("--sources-per-context", type=int, default=16)
    parser.add_argument("--source-seed", type=int, default=92026)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--mask-source", default="uav")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _load_checkpoint_metadata(path):
    checkpoint = torch.load(path, map_location="cpu")
    metadata = {
        key: checkpoint.get(key)
        for key in PROTOCOL_KEYS
    }
    metadata.update(
        {
            "stage": checkpoint.get("stage"),
            "stage2_global_update": checkpoint.get("stage2_global_update"),
            "stage2_objective_semantics": checkpoint.get(
                "stage2_objective_semantics"
            ),
            "stage2_validation_metrics": checkpoint.get(
                "direct_cost_validation_metrics"
            ),
            "baseline_validation_metrics": checkpoint.get(
                "direct_cost_baseline_validation_metrics"
            ),
            "baseline_snapshot": checkpoint.get(
                "direct_cost_baseline_snapshot"
            ),
        }
    )
    del checkpoint
    return metadata


def _require_same_protocol(endpoint, pmta):
    for key in PROTOCOL_KEYS:
        if endpoint.get(key) != pmta.get(key):
            raise ValueError(
                f"Checkpoint validation protocol differs for {key}: "
                f"endpoint={endpoint.get(key)!r}, pmta={pmta.get(key)!r}"
            )
    if pmta.get("baseline_snapshot") is None:
        raise ValueError("PMTA checkpoint has no frozen Stage 1 snapshot")


def _build_validation_loader(metadata, args):
    environment_split = metadata["stage2_environment_split"]
    if not environment_split or not environment_split.get("validation"):
        raise ValueError("Checkpoint has no frozen validation environments")
    indices = metadata["fixed_validation_indices"]
    if not indices:
        raise ValueError("Checkpoint has no fixed validation indices")
    dataset, environments = make_partial_dataset(
        metadata["stage2_validation_data"],
        metadata["stage2_validation_split"],
        compute_stability_map=True,
        mask_seed=int(metadata["mask_seed"]),
        p_mask=float(metadata["p_mask"]),
        mask_mode="stage2_independent",
        mask_source=args.mask_source,
        vehicle_radius_meters=float(metadata["vehicle_radius_meters"]),
        environment_names=environment_split["validation"],
        dynamic_mask_noise=False,
        expected_environment_count=None,
        compute_stability_if_missing=True,
    )
    if list(environments) != list(environment_split["validation"]):
        raise ValueError("Reconstructed validation environment order changed")
    subset = Subset(dataset, [int(index) for index in indices])
    return DataLoader(
        subset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
    )


def _snapshots_equal(first, second):
    return all(
        torch.equal(
            torch.as_tensor(first[key], dtype=torch.bool).cpu(),
            torch.as_tensor(second[key], dtype=torch.bool).cpu(),
        )
        for key in first
    )


def _evaluate_checkpoint(
    name,
    checkpoint_path,
    loader,
    device,
    nfe_values,
    args,
    stage1_snapshot,
):
    model, _, checkpoint = load_model(checkpoint_path, device)
    checkpoint_summary = {
        "path": str(Path(checkpoint_path).resolve()),
        "stage": checkpoint.get("stage"),
        "stage2_global_update": checkpoint.get("stage2_global_update"),
        "stage2_objective_semantics": checkpoint.get(
            "stage2_objective_semantics"
        ),
    }
    del checkpoint
    results = {}
    snapshots = {}
    one_snapshot = None
    try:
        for nfe in nfe_values:
            print(f"Evaluating {name} at NFE={nfe}", flush=True)
            metrics, snapshot = evaluate_direct_cost_stage2(
                model,
                loader,
                device,
                sources_per_context=int(args.sources_per_context),
                seed=int(args.source_seed),
                baseline_snapshot=stage1_snapshot,
                return_snapshot=True,
                sampling_nfe=int(nfe),
            )
            if nfe == 1:
                one_snapshot = snapshot
            results[str(nfe)] = metrics
            snapshots[int(nfe)] = snapshot
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if one_snapshot is None:
        raise ValueError("NFE list must include 1")
    for nfe in nfe_values:
        results[str(nfe)]["paired_vs_same_model_1nfe"] = (
            _direct_cost_paired_transition_metrics(
                snapshots[int(nfe)], one_snapshot
            )
        )
    return checkpoint_summary, results, snapshots


def _metric_deltas(results):
    keys = (
        "task_cost",
        "safe_at_1",
        "safe_at_k",
        "strict_valid_rate",
        "strict_to_invalid_rate",
        "curvature_regression_rate",
    )
    baseline = results["1"]
    return {
        nfe: {
            key: float(metrics[key]) - float(baseline[key])
            for key in keys
        }
        for nfe, metrics in results.items()
        if nfe != "1"
    }


def main():
    args = _parse_args()
    nfe_values = sorted(set(int(value) for value in args.nfe))
    if not nfe_values or nfe_values[0] < 1 or 1 not in nfe_values:
        raise ValueError("--nfe must contain positive values including 1")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    endpoint_metadata = _load_checkpoint_metadata(args.endpoint_checkpoint)
    pmta_metadata = _load_checkpoint_metadata(args.pmta_checkpoint)
    _require_same_protocol(endpoint_metadata, pmta_metadata)
    loader = _build_validation_loader(pmta_metadata, args)
    frozen_stage1_snapshot = pmta_metadata["baseline_snapshot"]

    model_paths = {
        "stage1": args.stage1_checkpoint,
        "endpoint_stage2": args.endpoint_checkpoint,
        "random_interval_stage2": args.pmta_checkpoint,
    }
    checkpoint_summaries = {}
    evaluations = {}
    all_snapshots = {}
    for name, path in model_paths.items():
        summary, results, snapshots = _evaluate_checkpoint(
            name,
            path,
            loader,
            device,
            nfe_values,
            args,
            frozen_stage1_snapshot,
        )
        checkpoint_summaries[name] = summary
        evaluations[name] = results
        all_snapshots[name] = snapshots

    if not _snapshots_equal(
        all_snapshots["stage1"][1], frozen_stage1_snapshot
    ):
        raise RuntimeError(
            "Recomputed Stage 1 NFE=1 snapshot differs from the frozen baseline"
        )

    endpoint_vs_random = {}
    for nfe in nfe_values:
        endpoint_vs_random[str(nfe)] = {
            "random_interval_minus_endpoint": {
                key: (
                    float(evaluations["random_interval_stage2"][str(nfe)][key])
                    - float(evaluations["endpoint_stage2"][str(nfe)][key])
                )
                for key in (
                    "task_cost",
                    "safe_at_1",
                    "safe_at_k",
                    "strict_valid_rate",
                    "strict_to_invalid_rate",
                    "curvature_regression_rate",
                )
            },
            "paired_random_interval_vs_endpoint": (
                _direct_cost_paired_transition_metrics(
                    all_snapshots["random_interval_stage2"][nfe],
                    all_snapshots["endpoint_stage2"][nfe],
                )
            ),
        }

    report = {
        "evidence_label": "validation_diagnostic",
        "final_test_accessed": False,
        "sampling": {
            "solver": "meanflow_equal_interval_euler",
            "nfe": nfe_values,
            "conditions": len(pmta_metadata["fixed_validation_indices"]),
            "sources_per_context": int(args.sources_per_context),
            "source_seed": int(args.source_seed),
            "source_pairing": "identical_across_checkpoints_and_nfe",
        },
        "validation_protocol": {
            key: pmta_metadata.get(key)
            for key in PROTOCOL_KEYS
            if key != "fixed_validation_indices"
        },
        "fixed_validation_indices": pmta_metadata[
            "fixed_validation_indices"
        ],
        "checkpoints": checkpoint_summaries,
        "evaluations": evaluations,
        "within_model_delta_from_1nfe": {
            name: _metric_deltas(results)
            for name, results in evaluations.items()
        },
        "random_interval_vs_endpoint": endpoint_vs_random,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(f"Wrote {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
