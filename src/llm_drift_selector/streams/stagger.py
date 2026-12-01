from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from river.datasets import synth

from llm_drift_selector.streams.seeds import sample_non_consecutive_sequence
from llm_drift_selector.types import BlockSpec, EvaluatorExample, StreamExample


# River STAGGER maps classification_function in {0, 1, 2} to the 3 canonical rules:
# 0: size == 'small' and color == 'red'
# 1: color == 'green' or shape == 'circle'
# 2: size == 'medium' or size == 'large'
STAGGER_CONTEXT_TO_RULE: dict[str, int] = {
    "A": 0,
    "B": 1,
    "C": 2,
}

DEFAULT_STAGGER_SEQUENCE: tuple[str, ...] = ("A", "B", "A", "C", "B")


@dataclass(frozen=True)
class GeneratedStream:
    """Complete deterministic stream plus evaluator metadata."""

    dataset_name: str
    seed: int
    blocks: list[BlockSpec]
    records: list[EvaluatorExample]
    feature_names: list[str]
    class_values: list[Any]
    categorical_features: tuple[str, ...] = ()


def build_stagger_stream(
    sequence: Sequence[str] | None = None,
    block_size: int = 1000,
    seed: int = 42,
    repeats_per_context: int = 2,
) -> GeneratedStream:
    """Generate a recurring STAGGER concept-drift stream via River.

    If `sequence` is None, varies the context ordering deterministically by `seed`.
    Each block receives a distinct stream slice seeded deterministically so
    repeated occurrences of the same rule produce fresh observations.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    if sequence is None:
        resolved_seq = sample_non_consecutive_sequence(
            contexts=sorted(STAGGER_CONTEXT_TO_RULE.keys()),
            repeats_per_context=repeats_per_context,
            seed=seed,
        )
    else:
        resolved_seq = list(sequence)

    if not resolved_seq:
        raise ValueError("sequence must be non-empty")

    blocks: list[BlockSpec] = []
    records: list[EvaluatorExample] = []

    for block_idx, context_id in enumerate(resolved_seq):
        if context_id not in STAGGER_CONTEXT_TO_RULE:
            valid = ", ".join(sorted(STAGGER_CONTEXT_TO_RULE))
            raise ValueError(f"Unknown STAGGER context '{context_id}'. Expected one of: {valid}")

        rule_fn = STAGGER_CONTEXT_TO_RULE[context_id]
        block_seed = seed * 1009 + block_idx * 97 + rule_fn * 13
        gen = synth.STAGGER(classification_function=rule_fn, seed=block_seed)

        blocks.append(BlockSpec(block_index=block_idx, context_id=context_id, size=block_size))
        for idx_in_block, (x, y) in enumerate(gen.take(block_size)):
            records.append(
                EvaluatorExample(
                    example=StreamExample(features=dict(x), label=bool(y)),
                    context_id=context_id,
                    block_index=block_idx,
                    index_in_block=idx_in_block,
                )
            )

    return GeneratedStream(
        dataset_name="STAGGER",
        seed=seed,
        blocks=blocks,
        records=records,
        feature_names=["size", "color", "shape"],
        class_values=[False, True],
        categorical_features=("size", "color", "shape"),
    )
