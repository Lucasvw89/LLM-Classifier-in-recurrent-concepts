from __future__ import annotations

import random
from typing import Sequence


# Fixed, disjoint seed sets: development seeds must never overlap test seeds.
DEV_SEEDS: tuple[int, ...] = (101, 102, 103)
TEST_SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5)


def sample_non_consecutive_sequence(
    contexts: Sequence[str],
    repeats_per_context: int,
    seed: int,
) -> list[str]:
    """Build a deterministic sequence where each context appears `repeats_per_context` times
    and no two consecutive blocks share the same context.
    """
    if len(contexts) < 2:
        raise ValueError("Need at least 2 distinct contexts to form drifts")
    if repeats_per_context < 1:
        raise ValueError("repeats_per_context must be >= 1")

    pool = list(contexts) * repeats_per_context
    rng = random.Random(seed)

    # Try random shuffles first (fast and uniform for small sequences), then greedy repair.
    for _ in range(500):
        rng.shuffle(pool)
        if all(pool[i] != pool[i - 1] for i in range(1, len(pool))):
            return list(pool)

    # Fallback constructive non-adjacent arrangement
    remaining = {c: repeats_per_context for c in contexts}
    seq: list[str] = []
    prev: str | None = None
    while len(seq) < len(contexts) * repeats_per_context:
        candidates = [c for c, cnt in remaining.items() if cnt > 0 and c != prev]
        if not candidates:
            raise RuntimeError("Failed to construct non-consecutive context sequence")
        # Prefer contexts with highest remaining count (ties broken randomly)
        rng.shuffle(candidates)
        candidates.sort(key=lambda c: remaining[c], reverse=True)
        chosen = candidates[0]
        seq.append(chosen)
        remaining[chosen] -= 1
        prev = chosen
    return seq
