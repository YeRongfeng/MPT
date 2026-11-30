"""Merge deterministic baseline-evaluation shards with protocol checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from baselines.common import summarize_records


IGNORED_FIELDS = {"complete", "expected_task_count", "records", "summary", "task_shard_index"}


def _task_key(record: Dict[str, Any]) -> Tuple[str, int]:
    return str(record["environment"]), int(record["path_id"])


def merge_shards(paths: List[Path]) -> Dict[str, Any]:
    if not paths:
        raise ValueError("at least one shard is required")
    payloads = [json.loads(Path(path).read_text()) for path in paths]
    reference = payloads[0]
    shard_count = int(reference.get("task_shard_count", 1))
    if shard_count != len(payloads):
        raise ValueError(
            f"expected {shard_count} shard files, received {len(payloads)}"
        )
    indices = set()
    records = []
    expected_total = 0
    for payload in payloads:
        if not bool(payload.get("complete", False)):
            raise ValueError("cannot merge an incomplete shard")
        for key in (reference.keys() | payload.keys()) - IGNORED_FIELDS:
            if reference.get(key) != payload.get(key):
                raise ValueError(f"shard protocol differs for {key}")
        index = int(payload["task_shard_index"])
        if index in indices:
            raise ValueError(f"duplicate shard index {index}")
        indices.add(index)
        shard_records = payload.get("records", [])
        if len(shard_records) != int(payload["expected_task_count"]):
            raise ValueError(f"shard {index} task denominator mismatch")
        expected_total += int(payload["expected_task_count"])
        records.extend(shard_records)
    if indices != set(range(shard_count)):
        raise ValueError("shard index set is incomplete")
    keys = [_task_key(record) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError("merged evaluation contains duplicate task keys")
    result = {
        key: value
        for key, value in reference.items()
        if key not in {"records", "summary", "complete", "expected_task_count"}
    }
    result.update(
        {
            "task_shard_count": 1,
            "task_shard_index": 0,
            "merged_from_shards": [str(path) for path in paths],
            "expected_task_count": expected_total,
            "complete": len(records) == expected_total,
            "summary": summarize_records(records),
            "records": sorted(records, key=_task_key),
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = merge_shards(args.shards)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(args.output)
    print(json.dumps(payload["summary"], indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
