from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence, TextIO

import numpy as np

from llm_drift_selector.classifiers.base import ClassifierFactory
from llm_drift_selector.eval.experiment1 import (
    DecisionLogRecord,
    run_experiment1,
    summarize_experiment1,
)
from llm_drift_selector.eval.paired import PairedDifferenceRow, compute_paired_differences
from llm_drift_selector.logging_utils import append_decision_jsonl, load_decision_jsonl
from llm_drift_selector.selectors.base import Selector
from llm_drift_selector.streams.stagger import GeneratedStream


@dataclass(frozen=True)
class PerSeedSummaryRow:
    """Experiment 1 metrics for one selector on a single seed."""

    dataset: str
    split: str
    seed: int
    window_size: int
    selector_name: str
    total_decisions: int
    num_recurrences: int
    num_first_occurrences: int
    recurrence_recoveries: int
    recurrence_recovery_rate: float
    first_occurrence_reuses: int
    total_errors_next_200: int
    mean_errors_next_200: float
    mean_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    python_usage_rate: float
    total_python_execs: int
    total_python_failures: int
    mean_tokens_per_decision: float = 0.0
    mean_python_execs_per_decision: float = 0.0
    mean_errors_same_context: float | None = None
    mean_errors_wrong_context: float | None = None
    mean_errors_new_classifier: float | None = None


@dataclass(frozen=True)
class MultiSeedSummary:
    """Mean and dispersion across seeds for one selector."""

    dataset: str
    split: str
    window_size: int
    num_seeds: int
    selector_name: str
    mean_recovery_rate: float
    std_recovery_rate: float
    mean_first_occurrence_reuses: float
    total_first_occurrence_reuses: int
    mean_errors_next_200: float
    std_errors_next_200: float
    mean_latency_ms: float
    mean_python_usage_rate: float
    total_prompt_tokens: int
    total_completion_tokens: int
    iqr_recovery_rate: float = 0.0
    iqr_errors_next_200: float = 0.0
    std_latency_ms: float = 0.0
    iqr_latency_ms: float = 0.0
    mean_tokens_per_decision: float = 0.0
    std_tokens_per_decision: float = 0.0
    mean_python_execs_per_decision: float = 0.0
    total_python_execs: int = 0
    total_python_failures: int = 0
    python_failure_rate: float = 0.0
    mean_errors_same_context: float | None = None
    mean_errors_wrong_context: float | None = None
    mean_errors_new_classifier: float | None = None


@dataclass(frozen=True)
class MultiSeedResult:
    """Combined outputs from a multi-seed Experiment 1 execution."""

    decision_logs: list[DecisionLogRecord]
    per_seed_rows: list[PerSeedSummaryRow]
    aggregated: list[MultiSeedSummary]
    paired_differences: list[PairedDifferenceRow] = field(default_factory=list)


def _outcome_error_means(
    logs: Sequence[DecisionLogRecord],
) -> tuple[float | None, float | None, float | None]:
    same_errs: list[int] = []
    wrong_errs: list[int] = []
    new_errs: list[int] = []
    for r in logs:
        if r.action == "NEW" or r.chosen_context is None:
            new_errs.append(r.errors_next_200)
        elif r.chosen_context == r.true_context:
            same_errs.append(r.errors_next_200)
        else:
            wrong_errs.append(r.errors_next_200)
    return (
        float(np.mean(same_errs)) if same_errs else None,
        float(np.mean(wrong_errs)) if wrong_errs else None,
        float(np.mean(new_errs)) if new_errs else None,
    )


def build_per_seed_rows_from_logs(
    logs: Sequence[DecisionLogRecord],
    split_name: str = "unknown",
    selector_order: list[str] | None = None,
) -> list[PerSeedSummaryRow]:
    """Recompute PerSeedSummaryRow entries from raw DecisionLogRecord entries."""
    grouped: dict[tuple[str, int, int], list[DecisionLogRecord]] = defaultdict(list)
    for rec in logs:
        grouped[(rec.dataset, rec.window_size, rec.seed)].append(rec)

    rows: list[PerSeedSummaryRow] = []
    for (dataset_name, window_size, seed), seed_logs in sorted(grouped.items()):
        summaries = summarize_experiment1(seed_logs, selector_order=selector_order)
        logs_by_sel: dict[str, list[DecisionLogRecord]] = defaultdict(list)
        for r in seed_logs:
            logs_by_sel[r.selector_name].append(r)

        for s in summaries:
            sel_logs = logs_by_sel[s.selector_name]
            same_err, wrong_err, new_err = _outcome_error_means(sel_logs)
            total_tok = s.total_prompt_tokens + s.total_completion_tokens
            rows.append(
                PerSeedSummaryRow(
                    dataset=dataset_name,
                    split=split_name,
                    seed=seed,
                    window_size=window_size,
                    selector_name=s.selector_name,
                    total_decisions=s.total_decisions,
                    num_recurrences=s.num_recurrences,
                    num_first_occurrences=s.num_first_occurrences,
                    recurrence_recoveries=s.recurrence_recoveries,
                    recurrence_recovery_rate=s.recurrence_recovery_rate,
                    first_occurrence_reuses=s.first_occurrence_reuses,
                    total_errors_next_200=s.total_errors_next_200,
                    mean_errors_next_200=s.mean_errors_next_200,
                    mean_latency_ms=s.mean_latency_ms,
                    total_prompt_tokens=s.total_prompt_tokens,
                    total_completion_tokens=s.total_completion_tokens,
                    python_usage_rate=s.python_usage_rate,
                    total_python_execs=s.total_python_execs,
                    total_python_failures=s.total_python_failures,
                    mean_tokens_per_decision=(total_tok / s.total_decisions) if s.total_decisions else 0.0,
                    mean_python_execs_per_decision=(s.total_python_execs / s.total_decisions) if s.total_decisions else 0.0,
                    mean_errors_same_context=same_err,
                    mean_errors_wrong_context=wrong_err,
                    mean_errors_new_classifier=new_err,
                )
            )
    return rows


def run_experiment1_multi_seed(
    dataset_name: str,
    split_name: str,
    seeds: Sequence[int],
    stream_builder: Callable[[int], GeneratedStream],
    selectors: list[Selector],
    window_size: int = 32,
    eval_horizon: int = 200,
    history_sample_size: int = 32,
    classifier_factory: ClassifierFactory | None = None,
    checkpoint_dir: Path | None = None,
    progress_stream: TextIO | None = None,
) -> MultiSeedResult:
    """Execute Experiment 1 across multiple seeds, keeping identical streams across selectors.

    When `checkpoint_dir` is set, decisions are appended to `decisions.jsonl` as each completes,
    and any previously saved `(seed, selector_name, block_index)` records are resumed without
    re-invoking selectors.
    """
    if not seeds:
        raise ValueError("seeds must be non-empty")

    cached_by_seed: dict[int, dict[tuple[str, int], DecisionLogRecord]] = defaultdict(dict)
    decisions_file: Path | None = None
    if checkpoint_dir is not None:
        decisions_file = checkpoint_dir / "decisions.jsonl"
        for rec in load_decision_jsonl(decisions_file):
            if rec.dataset == dataset_name and rec.window_size == window_size:
                cached_by_seed[rec.seed][(rec.selector_name, rec.block_index)] = rec

    on_decision_cb = (
        (lambda rec, _p=decisions_file: append_decision_jsonl(_p, rec))
        if decisions_file is not None
        else None
    )

    all_logs: list[DecisionLogRecord] = []

    for seed_idx, seed in enumerate(seeds, start=1):
        if progress_stream is not None:
            progress_stream.write(
                f"\n=== Seed {seed_idx}/{len(seeds)} (seed={seed}, dataset={dataset_name}, w={window_size}) ===\n"
            )
            progress_stream.flush()
        stream = stream_builder(seed)
        logs, _ = run_experiment1(
            stream=stream,
            selectors=selectors,
            window_size=window_size,
            eval_horizon=eval_horizon,
            history_sample_size=history_sample_size,
            classifier_factory=classifier_factory,
            existing_records=cached_by_seed.get(seed),
            on_decision=on_decision_cb,
            progress_stream=progress_stream,
        )
        all_logs.extend(logs)

    selector_order = [s.name for s in selectors]
    per_seed_rows = build_per_seed_rows_from_logs(
        all_logs,
        split_name=split_name,
        selector_order=selector_order,
    )
    aggregated = aggregate_multi_seed_rows(
        per_seed_rows,
        selector_order=selector_order,
        decision_logs=all_logs,
    )
    paired_diffs = compute_paired_differences(per_seed_rows)
    return MultiSeedResult(
        decision_logs=all_logs,
        per_seed_rows=per_seed_rows,
        aggregated=aggregated,
        paired_differences=paired_diffs,
    )


def _iqr(arr: np.ndarray) -> float:
    q25, q75 = np.percentile(arr, [25, 75])
    return float(q75 - q25)


def aggregate_multi_seed_rows(
    rows: list[PerSeedSummaryRow],
    selector_order: list[str] | None = None,
    decision_logs: Sequence[DecisionLogRecord] | None = None,
) -> list[MultiSeedSummary]:
    by_group: dict[tuple[str, str, int, str], list[PerSeedSummaryRow]] = defaultdict(list)
    seen_selectors: list[str] = []
    seen_groups: list[tuple[str, str, int]] = []

    for row in rows:
        gkey = (row.dataset, row.split, row.window_size)
        if gkey not in seen_groups:
            seen_groups.append(gkey)
        if row.selector_name not in seen_selectors:
            seen_selectors.append(row.selector_name)
        by_group[(row.dataset, row.split, row.window_size, row.selector_name)].append(row)

    logs_by_group: dict[tuple[str, int, str], list[DecisionLogRecord]] = defaultdict(list)
    if decision_logs:
        for rec in decision_logs:
            logs_by_group[(rec.dataset, rec.window_size, rec.selector_name)].append(rec)

    names = selector_order if selector_order is not None else sorted(seen_selectors)
    aggregated: list[MultiSeedSummary] = []

    for dataset, split, window_size in seen_groups:
        for name in names:
            group = by_group.get((dataset, split, window_size, name), [])
            if not group:
                continue

            recov = np.asarray([r.recurrence_recovery_rate for r in group], dtype=float)
            errs = np.asarray([r.mean_errors_next_200 for r in group], dtype=float)
            reuses = np.asarray([r.first_occurrence_reuses for r in group], dtype=float)
            lats = np.asarray([r.mean_latency_ms for r in group], dtype=float)
            toks = np.asarray([r.mean_tokens_per_decision for r in group], dtype=float)
            ddof = 1 if len(group) > 1 else 0

            tot_py_exec = sum(r.total_python_execs for r in group)
            tot_py_fail = sum(r.total_python_failures for r in group)
            tot_dec = sum(r.total_decisions for r in group)

            if decision_logs:
                same_err, wrong_err, new_err = _outcome_error_means(
                    logs_by_group.get((dataset, window_size, name), [])
                )
            else:
                same_vals = [r.mean_errors_same_context for r in group if r.mean_errors_same_context is not None]
                wrong_vals = [r.mean_errors_wrong_context for r in group if r.mean_errors_wrong_context is not None]
                new_vals = [r.mean_errors_new_classifier for r in group if r.mean_errors_new_classifier is not None]
                same_err = float(np.mean(same_vals)) if same_vals else None
                wrong_err = float(np.mean(wrong_vals)) if wrong_vals else None
                new_err = float(np.mean(new_vals)) if new_vals else None

            aggregated.append(
                MultiSeedSummary(
                    dataset=dataset,
                    split=split,
                    window_size=window_size,
                    num_seeds=len(group),
                    selector_name=name,
                    mean_recovery_rate=float(np.mean(recov)),
                    std_recovery_rate=float(np.std(recov, ddof=ddof)),
                    mean_first_occurrence_reuses=float(np.mean(reuses)),
                    total_first_occurrence_reuses=int(np.sum(reuses)),
                    mean_errors_next_200=float(np.mean(errs)),
                    std_errors_next_200=float(np.std(errs, ddof=ddof)),
                    mean_latency_ms=float(np.mean(lats)),
                    mean_python_usage_rate=float(np.mean([r.python_usage_rate for r in group])),
                    total_prompt_tokens=sum(r.total_prompt_tokens for r in group),
                    total_completion_tokens=sum(r.total_completion_tokens for r in group),
                    iqr_recovery_rate=_iqr(recov),
                    iqr_errors_next_200=_iqr(errs),
                    std_latency_ms=float(np.std(lats, ddof=ddof)),
                    iqr_latency_ms=_iqr(lats),
                    mean_tokens_per_decision=float(np.mean(toks)),
                    std_tokens_per_decision=float(np.std(toks, ddof=ddof)),
                    mean_python_execs_per_decision=(tot_py_exec / tot_dec) if tot_dec else 0.0,
                    total_python_execs=tot_py_exec,
                    total_python_failures=tot_py_fail,
                    python_failure_rate=(tot_py_fail / tot_py_exec) if tot_py_exec else 0.0,
                    mean_errors_same_context=same_err,
                    mean_errors_wrong_context=wrong_err,
                    mean_errors_new_classifier=new_err,
                )
            )

    return aggregated
