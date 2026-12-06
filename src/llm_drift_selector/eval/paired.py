from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np

from llm_drift_selector.eval.experiment1 import DecisionLogRecord
from llm_drift_selector.logging_utils import load_decision_jsonl

if TYPE_CHECKING:
    from llm_drift_selector.eval.multi_seed import PerSeedSummaryRow


BASELINE_PREFIX = "baseline_"


@dataclass(frozen=True)
class PairedDifferenceRow:
    """Paired per-seed difference (selector_a - selector_b) with mean and dispersion."""

    dataset: str
    split: str
    window_size: int
    comparison_type: str
    selector_a: str
    selector_b: str
    num_paired_seeds: int
    seeds: list[int]

    mean_diff_recovery_rate: float
    std_diff_recovery_rate: float
    median_diff_recovery_rate: float
    iqr_diff_recovery_rate: float

    mean_diff_first_occurrence_reuses: float
    std_diff_first_occurrence_reuses: float
    iqr_diff_first_occurrence_reuses: float

    mean_diff_errors_next_200: float
    std_diff_errors_next_200: float
    median_diff_errors_next_200: float
    iqr_diff_errors_next_200: float

    mean_diff_latency_ms: float
    std_diff_latency_ms: float
    iqr_diff_latency_ms: float

    mean_diff_tokens_per_decision: float
    std_diff_tokens_per_decision: float
    iqr_diff_tokens_per_decision: float

    mean_diff_python_usage_rate: float
    std_diff_python_usage_rate: float


def _stats(values: list[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=float)
    ddof = 1 if len(arr) > 1 else 0
    q25, q75 = np.percentile(arr, [25, 75])
    return (
        float(np.mean(arr)),
        float(np.std(arr, ddof=ddof)),
        float(np.median(arr)),
        float(q75 - q25),
    )


def _split_llm_mode(name: str) -> tuple[str, str] | None:
    if name.startswith(BASELINE_PREFIX):
        return None
    if name.endswith("_python"):
        return name[: -len("_python")], "python"
    if name.endswith("_direct"):
        return name[: -len("_direct")], "direct"
    return None


def discover_comparison_pairs(
    selector_names: Sequence[str],
) -> list[tuple[str, str, str]]:
    """Discover proposal-relevant pairs: (comparison_type, selector_a, selector_b)."""
    names = list(dict.fromkeys(selector_names))
    pairs: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(comp_type: str, a: str, b: str) -> None:
        if a != b and (a, b) not in seen:
            seen.add((a, b))
            pairs.append((comp_type, a, b))

    by_model: dict[str, dict[str, str]] = defaultdict(dict)
    llm_names: list[str] = []
    baseline_names: list[str] = []

    for n in names:
        if n.startswith(BASELINE_PREFIX) or n.startswith("select_"):
            baseline_names.append(n)
            continue
        llm_names.append(n)
        parsed = _split_llm_mode(n)
        if parsed is not None:
            model_prefix, mode = parsed
            by_model[model_prefix][mode] = n

    # 1. Within-model: Optional Python minus Direct
    for model_prefix, modes in by_model.items():
        if "python" in modes and "direct" in modes:
            _add("python_vs_direct", modes["python"], modes["direct"])

    # 2. Cross-model within same mode (e.g. GPT-6 Sol vs Qwen3-32B)
    models = list(by_model.keys())
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m1, m2 = models[i], models[j]
            for mode in ("direct", "python"):
                if mode in by_model[m1] and mode in by_model[m2]:
                    _add("model_vs_model", by_model[m1][mode], by_model[m2][mode])

    # 3. Each LLM selector minus each baseline
    for llm in llm_names:
        for base in baseline_names:
            _add("llm_vs_baseline", llm, base)

    return pairs


def compute_paired_differences(
    per_seed_rows: Sequence[PerSeedSummaryRow],
    pairs: Sequence[tuple[str, str]] | None = None,
) -> list[PairedDifferenceRow]:
    """Compute paired per-seed differences grouped by (dataset, split, window_size)."""
    grouped: dict[tuple[str, str, int], list[PerSeedSummaryRow]] = defaultdict(list)
    for row in per_seed_rows:
        grouped[(row.dataset, row.split, row.window_size)].append(row)

    results: list[PairedDifferenceRow] = []
    for (dataset, split, window_size), group_rows in sorted(grouped.items()):
        by_sel_seed: dict[str, dict[int, PerSeedSummaryRow]] = defaultdict(dict)
        sel_order: list[str] = []
        for r in group_rows:
            if r.selector_name not in by_sel_seed:
                sel_order.append(r.selector_name)
            by_sel_seed[r.selector_name][r.seed] = r

        if pairs is not None:
            pair_specs = [("custom", a, b) for a, b in pairs]
        else:
            pair_specs = discover_comparison_pairs(sel_order)

        for comp_type, sel_a, sel_b in pair_specs:
            if sel_a not in by_sel_seed or sel_b not in by_sel_seed:
                continue
            common_seeds = sorted(set(by_sel_seed[sel_a]) & set(by_sel_seed[sel_b]))
            if not common_seeds:
                continue

            d_recov: list[float] = []
            d_false: list[float] = []
            d_err: list[float] = []
            d_lat: list[float] = []
            d_tok: list[float] = []
            d_py: list[float] = []

            for sd in common_seeds:
                ra = by_sel_seed[sel_a][sd]
                rb = by_sel_seed[sel_b][sd]
                d_recov.append(ra.recurrence_recovery_rate - rb.recurrence_recovery_rate)
                d_false.append(float(ra.first_occurrence_reuses - rb.first_occurrence_reuses))
                d_err.append(ra.mean_errors_next_200 - rb.mean_errors_next_200)
                d_lat.append(ra.mean_latency_ms - rb.mean_latency_ms)
                d_tok.append(ra.mean_tokens_per_decision - rb.mean_tokens_per_decision)
                d_py.append(ra.python_usage_rate - rb.python_usage_rate)

            m_rec, s_rec, med_rec, iqr_rec = _stats(d_recov)
            m_fls, s_fls, _, iqr_fls = _stats(d_false)
            m_err, s_err, med_err, iqr_err = _stats(d_err)
            m_lat, s_lat, _, iqr_lat = _stats(d_lat)
            m_tok, s_tok, _, iqr_tok = _stats(d_tok)
            m_py, s_py, _, _ = _stats(d_py)

            results.append(
                PairedDifferenceRow(
                    dataset=dataset,
                    split=split,
                    window_size=window_size,
                    comparison_type=comp_type,
                    selector_a=sel_a,
                    selector_b=sel_b,
                    num_paired_seeds=len(common_seeds),
                    seeds=common_seeds,
                    mean_diff_recovery_rate=m_rec,
                    std_diff_recovery_rate=s_rec,
                    median_diff_recovery_rate=med_rec,
                    iqr_diff_recovery_rate=iqr_rec,
                    mean_diff_first_occurrence_reuses=m_fls,
                    std_diff_first_occurrence_reuses=s_fls,
                    iqr_diff_first_occurrence_reuses=iqr_fls,
                    mean_diff_errors_next_200=m_err,
                    std_diff_errors_next_200=s_err,
                    median_diff_errors_next_200=med_err,
                    iqr_diff_errors_next_200=iqr_err,
                    mean_diff_latency_ms=m_lat,
                    std_diff_latency_ms=s_lat,
                    iqr_diff_latency_ms=iqr_lat,
                    mean_diff_tokens_per_decision=m_tok,
                    std_diff_tokens_per_decision=s_tok,
                    iqr_diff_tokens_per_decision=iqr_tok,
                    mean_diff_python_usage_rate=m_py,
                    std_diff_python_usage_rate=s_py,
                )
            )

    return results


def load_logs_from_run_dirs(run_dirs: Sequence[Path | str]) -> list[DecisionLogRecord]:
    """Load and deduplicate decision logs across one or more run directories."""
    dedup: dict[tuple[str, int, int, str, int], DecisionLogRecord] = {}
    for d in run_dirs:
        p = Path(d)
        decisions_path = p if p.is_file() else (p / "decisions.jsonl")
        if not decisions_path.exists():
            raise FileNotFoundError(f"decisions.jsonl not found at '{decisions_path}'")
        for rec in load_decision_jsonl(decisions_path):
            key = (
                rec.dataset,
                rec.window_size,
                rec.seed,
                rec.selector_name,
                rec.block_index,
            )
            dedup[key] = rec
    return list(dedup.values())
