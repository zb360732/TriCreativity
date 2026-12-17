"""Dataset-level prompt enhancement utilities."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Sequence, TypeVar

from .executor import build_artifact

T = TypeVar("T")


def resolve_limit_count(total: int, limit: int | float | None) -> int | None:
    """Resolve an integer count or (0, 1) fraction limit against ``total`` items."""
    if limit is None:
        return None
    if isinstance(limit, bool):
        raise ValueError(f"Limit must be int, float, or None, got bool: {limit}")
    if isinstance(limit, float) and 0 < limit < 1:
        count = int(total * limit)
    else:
        count = int(limit)
    if count < 0:
        raise ValueError(f"Limit must be non-negative, got {limit}")
    return min(count, total)


def sample_subset_indices(total: int, limit: int | float | None, seed: int | None = 42) -> list[int]:
    """Return uniformly random indices without replacement when ``limit < total``."""
    limit_num = resolve_limit_count(total, limit)
    if limit_num is None or limit_num >= total:
        return list(range(total))
    if limit_num == 0:
        return []
    indices = list(range(total))
    random.Random(seed).shuffle(indices)
    return indices[:limit_num]


def select_random_subset(items: Sequence[T], limit: int | float | None, seed: int | None = 42) -> list[T]:
    """Select a random subset of ``items`` when ``limit`` is smaller than ``len(items)``."""
    items_list = list(items)
    indices = sample_subset_indices(len(items_list), limit, seed=seed)
    return [items_list[i] for i in indices]


def load_records(path: str | Path) -> list[dict[str, Any]]:
    data_path = Path(path)
    if data_path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        with data_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                if isinstance(payload, dict):
                    records.append(payload)
        return records
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return [item for item in payload["data"] if isinstance(item, dict)]
    raise ValueError(f"Unsupported dataset format: {data_path}")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def enhance_records(
    task_name: str,
    records: list[dict[str, Any]],
    limit: int | float | None = None,
    seed: int | None = 42,
) -> list[dict[str, Any]]:
    selected = select_random_subset(records, limit=limit, seed=seed)
    return [build_artifact(task_name, item) for item in selected]


def enhance_dataset_file(
    task_name: str,
    input_path: str | Path,
    output_path: str | Path,
    limit: int | float | None = None,
    seed: int | None = 42,
) -> list[dict[str, Any]]:
    rows = enhance_records(task_name, load_records(input_path), limit=limit, seed=seed)
    write_jsonl(output_path, rows)
    return rows
