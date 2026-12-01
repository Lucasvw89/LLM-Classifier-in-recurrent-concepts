from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

import pandas as pd

from llm_drift_selector.streams.seeds import sample_non_consecutive_sequence
from llm_drift_selector.streams.stagger import GeneratedStream
from llm_drift_selector.types import BlockSpec, EvaluatorExample, StreamExample


DEFAULT_AQT_PATH = Path(__file__).resolve().parents[3] / "data" / "raw" / "AedesQuinx.csv"
AQT_TEMP_RANGES: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
AQT_25_FEATURES: list[str] = [f"eh_{i}" for i in range(1, 26)]
AQT_26_FEATURES: list[str] = ["wbf", *AQT_25_FEATURES]
AQT_CLASSES: list[str] = ["AA", "CQ"]


def _context_label(temp_range: int) -> str:
    return f"T{temp_range}"


def load_aqt_dataframe(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load the Aedes-Culex (AQT) dataset and validate expected columns."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_AQT_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"AQT dataset not found at '{path}'. "
            "Place AedesQuinx.csv in data/raw/AedesQuinx.csv or pass --aqt-path."
        )

    df = pd.read_csv(path)
    required = set(AQT_26_FEATURES) | {"species", "temp_range"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"AQT dataset missing expected columns: {sorted(missing)}")
    return df


def build_aqt_stream(
    seed: int = 1,
    csv_path: Path | str | None = None,
    sequence: Sequence[str] | None = None,
    repeats_per_context: int = 2,
    reference_block_size: int = 4000,
    include_wbf: bool = False,
) -> GeneratedStream:
    """Build an AQT stream with recurring temperature-range blocks and ZERO overlap.

    Every reappearance of a temperature range uses strictly disjoint observations
    from `AedesQuinx.csv`. Block sizes take `reference_block_size` (4,000 in SELeCT)
    as reference and scale down to `available_rows // occurrences_in_stream` per context.
    """
    if reference_block_size <= 0:
        raise ValueError("reference_block_size must be positive")

    df = load_aqt_dataframe(csv_path)
    feature_names = list(AQT_26_FEATURES if include_wbf else AQT_25_FEATURES)
    contexts = [_context_label(t) for t in AQT_TEMP_RANGES]

    if sequence is None:
        context_seq = sample_non_consecutive_sequence(
            contexts=contexts,
            repeats_per_context=repeats_per_context,
            seed=seed,
        )
    else:
        context_seq = list(sequence)

    if not context_seq:
        raise ValueError("sequence must be non-empty")

    occ_counts = Counter(context_seq)

    # Partition rows per temperature range into disjoint, shuffled pools.
    pools_by_ctx: dict[str, list[tuple[int, StreamExample]]] = {}
    block_size_by_ctx: dict[str, int] = {}

    for temp_val in AQT_TEMP_RANGES:
        ctx = _context_label(temp_val)
        n_occ = occ_counts.get(ctx, 0)
        if n_occ == 0:
            continue

        sub_df = df[df["temp_range"] == temp_val].copy()
        available = len(sub_df)
        per_block = min(reference_block_size, available // n_occ)
        if per_block <= 0:
            raise ValueError(
                f"Context {ctx} has {available} rows, insufficient for {n_occ} occurrences"
            )
        block_size_by_ctx[ctx] = per_block

        # Shuffle deterministically using original row index preserved for disjointness checks.
        sub_df = sub_df.sample(frac=1.0, random_state=seed * 131 + temp_val).reset_index()
        rows: list[tuple[int, StreamExample]] = []
        for row in sub_df.itertuples(index=False):
            orig_idx = int(getattr(row, "index"))
            feats = {fname: float(getattr(row, fname)) for fname in feature_names}
            label = str(getattr(row, "species"))
            rows.append((orig_idx, StreamExample(features=feats, label=label)))
        pools_by_ctx[ctx] = rows

    cursor_by_ctx: dict[str, int] = {ctx: 0 for ctx in pools_by_ctx}
    used_source_indices: set[int] = set()
    blocks: list[BlockSpec] = []
    records: list[EvaluatorExample] = []

    for block_idx, ctx in enumerate(context_seq):
        if ctx not in pools_by_ctx:
            raise ValueError(f"Unknown AQT context '{ctx}'. Expected one of: {contexts}")
        b_size = block_size_by_ctx[ctx]
        start = cursor_by_ctx[ctx]
        end = start + b_size
        slice_rows = pools_by_ctx[ctx][start:end]
        cursor_by_ctx[ctx] = end

        blocks.append(BlockSpec(block_index=block_idx, context_id=ctx, size=len(slice_rows)))
        for idx_in_block, (orig_idx, ex) in enumerate(slice_rows):
            if orig_idx in used_source_indices:
                raise RuntimeError(f"Duplicate source observation detected: row {orig_idx}")
            used_source_indices.add(orig_idx)
            records.append(
                EvaluatorExample(
                    example=ex,
                    context_id=ctx,
                    block_index=block_idx,
                    index_in_block=idx_in_block,
                )
            )

    return GeneratedStream(
        dataset_name="AQT",
        seed=seed,
        blocks=blocks,
        records=records,
        feature_names=feature_names,
        class_values=list(AQT_CLASSES),
    )
