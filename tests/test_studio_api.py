"""End-to-end Studio checks on the public val/train pcseg datasets."""
import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch

from apps.studio.engine import Engine, encoded, observation_for
from apps.studio.server import StudioServer


MODELS = (
    "forest_stage2_main", "forest_stage2_balanced", "forest_stage2_strict_curv", "forest_stage1_prior",
    "baseline_pcseg", "baseline_clean", "baseline_hist",
)
OPTIONAL_MODELS = {
    "forest_stage2_hybrid_u15k": ("推荐新版：Hybrid 反事实+曲率裕度 u15k",
                                "runs/stage2_hybrid_cf_curv/u15000.pth"),
    "forest_stage2_curv_only_u12k5": ("消融对照：仅曲率裕度 u12.5k",
                                    "runs/stage2_abl_curv_only/u12500.pth"),
}
KEYS = dict(split="val", env="env000000")


@pytest.fixture(scope="module")
def studio():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    engine = Engine("cuda" if torch.cuda.is_available() else "cpu")
    with StudioServer(("127.0.0.1", 0), engine) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield engine, f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()
            engine.pool.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            torch.set_num_threads(previous_threads)


def api(studio, path, payload=None):
    request = Request(studio[1] + path, data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"}, method="GET" if payload is None else "POST")
    try:
        with urlopen(request, timeout=90) as response:
            content = response.read()
            return response.status, json.loads(content) if path.startswith("/api/") else content
    except HTTPError as error:
        return error.code, json.loads(error.read())


@pytest.fixture(scope="module")
def sample(studio):
    status, scene = api(studio, "/api/scene?split=val&env=env000000")
    assert status == 200
    task = scene["dataset_tasks"][0]
    return scene, dict(KEYS, start=task["start"], goal=task["goal"], source_seed=20260831,
                       mask_seed=20260821, curvature_limit=1.6)


def test_catalog_and_scene_whitelist(studio, sample):
    status, html = api(studio, "/")
    assert status == 200 and b"Path MeanFlow Studio" in html
    status, health = api(studio, "/api/health")
    assert status == 200 and health["status"] == "ok" and "loaded_models" in health
    if torch.cuda.is_available():
        assert health["gpu_name"] and health["memory"]["total_mib"] > 0
    status, catalog = api(studio, "/api/catalog")
    assert status == 200 and catalog["default_model_id"] == MODELS[0]
    repo = Path(__file__).resolve().parents[1]
    optional = [dict(id=key, label=label, checkpoint=path)
                for key, (label, path) in OPTIONAL_MODELS.items() if (repo / path).is_file()]
    assert [model["id"] for model in catalog["models"][:len(MODELS)]] == list(MODELS)
    assert catalog["models"][len(MODELS):] == optional
    assert set(catalog["splits"]) == {"val", "train"}
    assert all(names == [f"env{i:06d}" for i in range(100)] for names in catalog["splits"].values())
    for invalid in ("split=final&env=env000000", "split=val&env=..%2Fenv000000", "split=val&env=env000100"):
        assert api(studio, "/api/scene?" + invalid)[0] == 400
    assert api(studio, "/api/generate", dict(KEYS, split="test"))[0] == 400
    assert api(studio, "/api/scene?split=train&env=env000099")[0] == 200
    scene, _ = sample
    assert scene["bounds"] == [-10, 10, -10, 10]
    assert [task["id"] for task in scene["dataset_tasks"]] == list(range(10))
    assert all(np.array(task["expert"]).shape == (100, 3) for task in scene["dataset_tasks"])
    for key in ("elevation", "hillshade", "slope_deg", "stability_worst_margin",
                "stability_best_margin", "stability_risk", "pcseg_obstacle",
                "pcseg_eroded_forbidden", "combined_cost"):
        assert scene["layers"][key]["shape"] == [100, 100]
    assert scene["layers"]["normals_rgb"]["shape"] == [100, 100, 3]


def test_model_catalog_utf8_labels(studio):
    with urlopen(studio[1] + "/api/catalog", timeout=90) as response:
        assert response.status == 200
        assert response.headers.get_content_charset() == "utf-8"
        catalog = json.loads(response.read().decode("utf-8"))

    mojibake = set("鏂鐑鍨鎺悎浣鍏涓婄熀鐨路�")
    prefixes = ("二阶段", "一阶段先验", "对照基线", "推荐新版", "消融对照")
    labels = [model["label"] for model in catalog["models"]]
    assert labels[0].startswith("二阶段主模型")
    for label in labels:
        assert label.startswith(prefixes)
        assert mojibake.isdisjoint(label)


def test_observation_and_random_pose(studio, sample):
    _, request = sample
    for mode in ("full", "uav_survey", "uav_survey_dynamic"):
        status, obs = api(studio, "/api/uav_mask", dict(request, mode=mode))
        assert status == 200 and obs["uav_observation"]["shape"] == [100, 100]
        assert obs["effective_input_mask"]["shape"] == [100, 100]
        assert obs["auto_extra_obstacles"]["shape"] == [100, 100]
        assert obs["metadata"]["mode"] == mode and not obs["endpoint_errors"]
    assert obs["metadata"]["extra_obstacle_count"] > 0
    status, pair = api(studio, "/api/random_pose", dict(request, mode="uav_survey_dynamic",
                       prefer_hard=True, seed=1234, effective_free_mask=obs["effective_input_mask"]))
    assert status == 200 and pair["connected"]
    distance = np.linalg.norm(np.asarray(pair["start"])[:2] - pair["goal"][:2])
    assert 4 <= distance <= 14 and distance == pytest.approx(pair["distance_m"], abs=1e-5)
    assert pair["hard"] and pair["hard_reasons"]
    assert api(studio, "/api/random_pose", dict(KEYS, effective_free_mask=encoded(np.zeros((100, 100)), byte=True)))[0] == 400


def assert_candidates(model, k):
    assert len(model["candidates"]) == k
    assert sorted(model["gate_order"]) == list(range(k))
    assert model["gate_order"][0] == model["selected_index"]
    assert model["gate_passed"] == bool(model["gate_passed_count"])
    assert sum(row["gate_selected"] for row in model["candidates"]) == 1
    assert model["oracle_passed_count"] == sum(row["true_joint_ok"] for row in model["candidates"])
    assert model["latency_ms"] > 0
    for row in model["candidates"]:
        assert np.asarray(row["xy"]).shape == (200, 2)
        for key in ("yaw", "arc_s", "curvature", "elevation", "slope_deg",
                    "true_stability_margin", "vis_stability_margin", "status_flags"):
            assert len(row[key]) == 200
        assert row["peak_curvature"] == max(row["curvature"])
        assert row["min_stability_margin_m"] == min(row["true_stability_margin"])
        assert row["length_m"] == row["arc_s"][-1] > 0
        unsafe = {i for span in row["unsafe_segments"] for i in range(span["start_idx"], span["end_idx"] + 1)}
        assert unsafe == {i for i, flag in enumerate(row["status_flags"]) if flag}


def test_generation_ab_and_manual_obstacles(studio, sample):
    _, request = sample
    status, one = api(studio, "/api/generate", dict(request, k=1))
    assert status == 200
    assert_candidates(one["main"], 1)
    assert one["main"]["pairwise_distance_m"] == 0 and one["compare"] is None

    status, many = api(studio, "/api/generate", dict(request, k=16, compare_model_id=MODELS[-1]))
    assert status == 200
    assert many["effective_input_mask"]["shape"] == [100, 100]
    assert many["canonical_input_mask"]["shape"] == [120, 120]
    for slot in ("main", "compare"):
        assert_candidates(many[slot], 16)
        assert many[slot]["pairwise_distance_m"] > 0
    np.testing.assert_allclose(one["main"]["candidates"][0]["xy"], many["main"]["candidates"][0]["xy"], atol=3e-5)

    # A brush on the start must block generation and return a usable suggestion.
    x, y, _ = request["start"]
    painted = dict(request, k=1, extra_obstacles=[dict(x=x, y=y, radius=.7)])
    status, rejected = api(studio, "/api/generate", painted)
    assert status == 400 and "新增障碍" in rejected["endpoint_errors"]["start"]
    assert np.linalg.norm(np.array(rejected["snapped_start"][:2]) - [x, y]) >= .7
    assert api(studio, "/api/generate", dict(painted, start=rejected["snapped_start"]))[0] == 200
    status, outside = api(studio, "/api/generate", dict(request, k=1, start=[11, 1, 0]))
    assert status == 400 and outside["snapped_start"] is not None

    # A cross-map wall between the endpoints forces every spline to pass a
    # hand-drawn forbidden section, regardless of how the network responds.
    wall = np.zeros((100, 100), dtype=np.uint8)
    wall[49:52, :] = 1
    status, blocked = api(studio, "/api/generate", dict(request, k=1, extra_obstacles=wall.tolist()))
    assert status == 200
    row = blocked["main"]["candidates"][0]
    assert not row["true_extra_obs_ok"] and not row["true_forbidden_ok"]
    assert any(flag & 2 for flag in row["status_flags"])
    assert any(reason["flag"] == 2 for span in row["unsafe_segments"] for reason in span["reasons"])

    status, hidden = api(studio, "/api/generate", dict(request, k=1, curvature_limit=2.1,
                         manual_blind=encoded(wall, byte=True)))
    assert status == 200 and hidden["curvature_limit"] == 2.1
    row = hidden["main"]["candidates"][0]
    assert not row["true_visible_ok"] and row["true_extra_obs_ok"]
    assert any(flag & 4 for flag in row["status_flags"])
    assert row["true_curvature_ok"] == (row["peak_curvature"] <= 2.1 + 1e-6)

    status, loaded = api(studio, "/api/model", dict(model_id=MODELS[1], compare_model_id=MODELS[2]))
    assert status == 200 and loaded["loaded_models"] == [MODELS[1], MODELS[2]]
    if torch.cuda.is_available():
        assert loaded["memory"]["reserved_mib"] < 2048
    assert api(studio, "/api/model", dict(model_id=MODELS[3]))[0] == 200


@pytest.mark.parametrize("mode", ["uav_survey", "uav_survey_dynamic"])
def test_audit_response_matches_shared_auditor(studio, sample, monkeypatch, mode):
    from apps.studio import engine as implementation
    from path_meanflow.physics.auditor import trajectory_validity_metrics

    calls = []

    def capture(*args, **kwargs):
        metrics = trajectory_validity_metrics(*args, **kwargs)
        calls.append(metrics)
        return metrics

    monkeypatch.setattr(implementation, "trajectory_validity_metrics", capture)
    _, request = sample
    status, response = api(studio, "/api/generate", dict(request, mode=mode, k=16))
    assert status == 200 and calls
    rows = response["main"]["candidates"]
    assert len(rows) == 16
    def flattened(field):
        return torch.cat([item[field].cpu().reshape(-1) for item in calls]).tolist()
    assert [row["true_curvature_ok"] for row in rows] == flattened("curvature_ok")
    assert [row["true_stability_ok"] for row in rows] == flattened("stability_ok")
    assert [row["peak_curvature"] for row in rows] == pytest.approx(flattened("max_curvature"), abs=1e-6)
