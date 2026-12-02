"""Replay the pre-reorg forest inference cases on the deterministic CPU path."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from apps.studio.engine import Engine, read_pickle


FIXTURE = Path(__file__).with_name("fixtures") / "reorg_golden_snapshot.npz"
SNAPSHOT_MODEL_IDS = ("v3b_s2_u10000", "old_s2_u7200")
MODEL_IDS = ("forest_stage2_main", "baseline_clean")
CASES = (
    ("env000000", "uav_v3_static", None),
    ("env000000", "uav_v3_dynamic", None),
    ("env000002", "full", None),
    ("env000056", "full", 0.50),
)


def case_request(engine, case):
    env, mode, radius = case
    mode = {"uav_v3_static": "uav_survey", "uav_v3_dynamic": "uav_survey_dynamic"}.get(mode, mode)
    task = engine.scene("val", env).tasks[0]
    request = {
        "split": "val", "env": env, "mode": mode, "start": task["start"], "goal": task["goal"],
        "model_id": MODEL_IDS[0], "compare_model_id": MODEL_IDS[1], "k": 16,
        "source_seed": 20260831, "mask_seed": 20260821, "curvature_limit": 1.6,
    }
    if radius is not None:
        # Use the original expert midpoint, following the frozen circle evaluation's placement.
        expert = read_pickle(engine.scenes["val"][env] / "path_0.p")["path"]
        x, y = map(float, np.asarray(expert[len(expert) // 2][:2], dtype=np.float32))
        request["extra_obstacles"] = [{"x": x, "y": y, "radius": radius}]
    return request


def snapshot_values(response):
    mask = response["canonical_input_mask"]
    canonical_mask = np.frombuffer(base64.b64decode(mask["data"]), dtype=np.uint8).reshape(mask["shape"])
    for model in (response["main"], response["compare"]):
        candidates = model["candidates"]
        all_xy = np.asarray([candidate["xy"] for candidate in candidates], dtype=np.float32)
        selected_index = model["selected_index"]
        selected = candidates[selected_index]
        assert all_xy.shape == (16, 200, 2)
        yield {
            "selected_index": np.asarray(selected_index),
            "gate_passed": np.asarray(model["gate_passed"]),
            "selected_xy_yaw": np.column_stack((all_xy[selected_index], np.asarray(selected["yaw"], np.float32))),
            "selected_peak_curvature": np.asarray(selected["peak_curvature"], np.float32),
            "selected_min_stability_margin": np.asarray(selected["min_stability_margin_m"], np.float32),
            "selected_gate_min_stability_margin": np.asarray(selected["gate_min_stability_margin_m"], np.float32),
            "all_candidate_xy": all_xy,
            "canonical_input_mask": canonical_mask,
        }


@pytest.fixture(scope="module")
def golden_engine():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield Engine("cpu")
    finally:
        torch.set_num_threads(original_threads)


@pytest.mark.parametrize("case_index,case", tuple(enumerate(CASES)), ids=("static", "dynamic", "full", "circle"))
def test_reorg_golden_regression(golden_engine, case_index, case):
    request = case_request(golden_engine, case)
    with np.load(FIXTURE, allow_pickle=False) as golden:
        expected_request = json.loads(golden[f"case_{case_index}_request"].item())
        expected_request["model_id"], expected_request["compare_model_id"] = MODEL_IDS
        expected_request["mode"] = {"uav_v3_static": "uav_survey",
                                    "uav_v3_dynamic": "uav_survey_dynamic"}.get(
            expected_request["mode"], expected_request["mode"])
        assert request == expected_request
        response = golden_engine.generate(request)
        for model_id, values in zip(SNAPSHOT_MODEL_IDS, snapshot_values(response)):
            for name, actual in values.items():
                key = f"case_{case_index}_{model_id}_{name}"
                expected = golden[key]
                assert actual.shape == expected.shape, key
                if np.issubdtype(actual.dtype, np.floating):
                    assert np.isfinite(actual).all() and np.isfinite(expected).all(), key
                    error = np.max(np.abs(actual - expected))
                    print(f"{key}: {error:.9g}")
                    assert error < 1e-5, key
                else:
                    np.testing.assert_array_equal(actual, expected, err_msg=key)
