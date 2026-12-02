"""Generate missing hard-evaluation stability maps inside baselines/."""

from __future__ import annotations

import argparse
from pathlib import Path

from baselines.evaluate import _checkpoint_environment_names
from path_meanflow.config import MAP_YAW_BINS, SAFETY_COST_CONFIG, STABILITY_MAP_FILENAME, discover_environments
from apps.data_tools.generate_stability_maps import process_one_env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--environment-list-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--environment-list-key",
        choices=["train", "validation"],
        default="validation",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("baselines/evaluation_assets/stability_maps_yaw_v5"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    split_dir = args.dataset_root / args.split
    available = discover_environments(split_dir)
    environments = _checkpoint_environment_names(
        args.environment_list_checkpoint,
        args.environment_list_key,
        available,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    for environment in environments:
        env_dir = split_dir / environment
        source_cache = env_dir / STABILITY_MAP_FILENAME
        if source_cache.is_file():
            status = "source_present"
            output = source_cache
        else:
            output = (args.output_root / f"{environment}.npz").resolve()
            status, output = process_one_env(
                env_path=env_dir,
                output_name=str(output),
                yaw_bins=MAP_YAW_BINS,
                yaw_weight=SAFETY_COST_CONFIG.yaw_esdf_weight,
                dry_run=args.dry_run,
            )
        counts[status] = counts.get(status, 0) + 1
        print(f"{environment}: {status}: {output}", flush=True)

    print(
        "Completed: " + ", ".join(f"{key}={value}" for key, value in counts.items()),
        flush=True,
    )


if __name__ == "__main__":
    main()
