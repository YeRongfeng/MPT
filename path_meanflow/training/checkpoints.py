"""Strict model loading and the metadata written by current training runs."""

from dataclasses import asdict
from pathlib import Path

import torch

from path_meanflow.config import SAFETY_COST_CONFIG
from path_meanflow.geometry.boundary_path import PATH_REPRESENTATION_SEMANTIC_VERSION
from path_meanflow.models.transformer import PathMeanFlowTransformer


CANONICALIZATION_SEMANTICS = "canonical_midpoint_frame"


def load_checkpoint(path, device="cpu"):
    return torch.load(Path(path), map_location=device, weights_only=False)


def model_from_checkpoint(checkpoint, device):
    if checkpoint["domain"] != "forest":
        raise ValueError("Expected a forest checkpoint")
    if checkpoint.get("representation_semantic_version") != PATH_REPRESENTATION_SEMANTIC_VERSION:
        raise ValueError("Expected a boundary-constrained 44-D path checkpoint")
    if checkpoint.get("canonicalization_semantics") != CANONICALIZATION_SEMANTICS:
        raise ValueError("Expected the canonical midpoint frame")
    model = PathMeanFlowTransformer(**checkpoint["model_args"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()


def save_checkpoint(path, model, model_args, **metadata):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(dict(metadata, model_state_dict=model.state_dict(), model_args=model_args,
                    domain="forest", representation_semantic_version=PATH_REPRESENTATION_SEMANTIC_VERSION,
                    canonicalization_semantics=CANONICALIZATION_SEMANTICS,
                    safety_cost_config=metadata.get("safety_cost_config", asdict(SAFETY_COST_CONFIG))), temporary)
    temporary.replace(path)
