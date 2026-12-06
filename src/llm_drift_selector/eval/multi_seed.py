from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence, TextIO

import numpy as np

from llm_drift_selector.classifiers.base import ClassifierFactory
from llm_drift_selector.eval.experiment1 import DecisionLogRecord, run_experiment1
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


@dataclass(frozen=True)
class MultiSeedResult:
    """Combined outputs from a multi-seed Experiment 1 execution."""

    decision_logs: list[DecisionLogRecord]
    per_seed_rows: list[PerSeedSummaryRow]
    aggregated: list[MultiSeedSummary]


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
    per_seed_rows: list[PerSeedSummaryRow] = []

    for seed_idx, seed in enumerate(seeds, start=1):
        if progress_stream is not None:
            progress_stream.write(
                f"\n=== Seed {seed_idx}/{len(seeds)} (seed={seed}, dataset={dataset_name}, w={window_size}) ===\n"
            )
            progress_stream.flush()
        stream = stream_builder(seed)
        logs, summaries = run_experiment1(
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
        for s in summaries:
            per_seed_rows.append(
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
                )
            )

    aggregated = aggregate_multi_seed_rows(
        per_seed_rows,
        selector_order=[s.name for s in selectors],
    )
    return MultiSeedResult(
        decision_logs=all_logs,
        per_seed_rows=per_seed_rows,
        aggregated=aggregated,
    )


def aggregate_multi_seed_rows(
    rows: list[PerSeedSummaryRow],
    selector_order: list[str] | None = None,
) -> list[MultiSeedSummary]:
    by_sel: dict[str, list[PerSeedSummaryRow]] = defaultdict(list)
    for row in rows:
        by_sel[row.selector_name].append(row)

    names = selector_order if selector_order is not None else sorted(by_sel.keys())
    aggregated: list[MultiSeedSummary] = []

    for name in names:
        group = by_sel.get(name, [])
        if not group:
            continue

        recov = np.asarray([r.recurrence_recovery_rate for r in group], dtype=float)
        errs = np.asarray([r.mean_errors_next_200 for r in group], dtype=float)
        reuses = np.asarray([r.first_occurrence_reuses for r in group], dtype=float)
        ddof = 1 if len(group) > 1 else 0

        aggregated.append(
            MultiSeedSummary(
                dataset=group[0].dataset,
                split=group[0].split,
                window_size=group[0].window_size,
                num_seeds=len(group),
                selector_name=name,
                mean_recovery_rate=float(np.mean(recov)),
                std_recovery_rate=float(np.std(recov, ddof=ddof)),
                mean_first_occurrence_reuses=float(np.mean(reuses)),
                total_first_occurrence_reuses=int(np.sum(reuses)),
                mean_errors_next_200=float(np.mean(errs)),
                std_errors_next_200=float(np.std(errs, ddof=ddof)),
                mean_latency_ms=float(np.mean([r.mean_latency_ms for r in group])),
                mean_python_usage_rate=float(np.mean([r.python_usage_rate for r in group])),
                total_prompt_tokens=sum(r.total_prompt_tokens for r in group),
                total_completion_tokens=sum(r.total_completion_tokens for r in group),
            )
        )

    return aggregated
