"""Evaluate registered checkpoints on paired forest development tasks."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path

import torch

from path_meanflow.training.config import read_yaml
from .engine import Engine, InputError


def benchmark(config_path, device, max_contexts=None):
    config = read_yaml(config_path)
    dataset = read_yaml(Path(config_path).parent / config["dataset_config"])
    if config["domain"] != dataset["domain"] or config["domain"] != "forest" or config["split"] != "val":
        raise ValueError("Expected the forest development validation split")
    if config["observation"] != "uav_survey" or config["visible_gate_points"] != 598:
        raise ValueError("Expected the UAV survey and 598-point Visible Gate")
    mode = {"none": "uav_survey", "corridor_dynamic": "uav_survey_dynamic"}[config["extra_obstacles"]]
    paths = {name: Path(path) for name, path in {"main": config["checkpoint"], **config["baselines"]}.items()}
    unavailable = [str(path) for path in paths.values() if not path.is_file()]
    if unavailable:
        raise FileNotFoundError(", ".join(unavailable))
    engine = Engine(device, dataset_root=dataset["root"], model_paths=paths)

    def tasks():
        for name in engine.scenes["val"]:
            scene = engine.scene("val", name)
            for task in scene.tasks:
                yield name, task

    results = {}
    # All checkpoint comparisons reuse the exact pose, observation and noise seeds.
    for name in paths:
        counts = Counter()
        rejected = Counter()
        for environment, task in islice(tasks(), max_contexts):
            counts["attempted"] += 1
            try:
                response = engine.generate(dict(
                    model_id=name, split="val", env=environment, start=task["start"], goal=task["goal"],
                    mode=mode, source_seed=config["source_seed"], mask_seed=config["mask_seed"],
                    k=config["num_candidates"], curvature_limit=config["curvature_limit"],
                ))["main"]
            except InputError as error:
                if "endpoint_errors" not in error.details:
                    raise
                rejected[str(error)] += 1
                continue
            candidates = response["candidates"]
            selected = candidates[response["selected_index"]]
            counts["scored"] += 1
            counts["safe_at_1"] += candidates[0]["true_joint_ok"]
            counts["oracle_safe_at_k"] += any(row["true_joint_ok"] for row in candidates)
            counts["selected_safe"] += selected["true_joint_ok"]
            counts["released"] += response["gate_passed"]
            counts["released_safe"] += response["gate_passed"] and selected["true_joint_ok"]
        results[name] = {"counts": dict(counts), "rejected_endpoints": dict(rejected),
                         "checkpoint": str(paths[name])}
    return dict(evidence="development_validation", config=config, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-contexts", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(benchmark(args.config, args.device, args.max_contexts), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
