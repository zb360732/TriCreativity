"""Deterministic seeded random subset sampling helpers."""

from __future__ import annotations

import random
from typing import List, Optional, Sequence, TypeVar, Union

T = TypeVar('T')


def resolve_limit_count(total: int, limit: Optional[Union[int, float]]) -> Optional[int]:
    """Resolve an integer count or (0, 1) fraction limit against ``total`` items."""
    if limit is None:
        return None
    if isinstance(limit, bool):
        raise ValueError(f'Limit must be int, float, or None, got bool: {limit}')
    if isinstance(limit, float) and 0 < limit < 1:
        count = int(total * limit)
    else:
        count = int(limit)
    if count < 0:
        raise ValueError(f'Limit must be non-negative, got {limit}')
    return min(count, total)


def sample_subset_indices(
    total: int,
    limit: Optional[Union[int, float]],
    seed: Optional[int] = 42,
) -> List[int]:
    """Return uniformly random indices without replacement when ``limit < total``.

    Uses a seeded Fisher-Yates shuffle of ``range(total)`` and slices the first
    ``limit_num`` positions so that smaller limits are prefixes of larger limits
    under the same seed while full runs keep original dataset order.
    """
    limit_num = resolve_limit_count(total, limit)
    if limit_num is None or limit_num >= total:
        return list(range(total))
    if limit_num == 0:
        return []
    indices = list(range(total))
    random.Random(seed).shuffle(indices)
    return indices[:limit_num]


def select_random_subset(
    items: Sequence[T],
    limit: Optional[Union[int, float]],
    seed: Optional[int] = 42,
) -> List[T]:
    """Select a random subset of ``items`` when ``limit`` is smaller than ``len(items)``."""
    items_list = list(items)
    indices = sample_subset_indices(len(items_list), limit, seed=seed)
    return [items_list[i] for i in indices]
