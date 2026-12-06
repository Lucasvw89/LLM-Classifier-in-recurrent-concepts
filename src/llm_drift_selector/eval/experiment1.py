from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Callable, TextIO

from llm_drift_selector.classifiers.base import (
    ClassifierFactory,
    make_hoeffding_tree_classifier,
    sample_stratified_history,
)
from llm_drift_selector.selectors.base import Selector, build_selection_request
from llm_drift_selector.streams.stagger import GeneratedStream
from llm_drift_selector.types import ClassifierSnapshot, PythonExecutionTrace, StreamExample


@dataclass(frozen=True)
class DecisionLogRecord:
    """Full audit record for a single selector decision on a block boundary."""

    dataset: str
    seed: int
    window_size: int
    selector_name: str
    block_index: int
    true_context: str
    is_recurrence: bool
    num_candidates: int
    action: str
    chosen_neutral_id: str | None
    chosen_snapshot_id: str | None
    chosen_context: str | None
    recovered_same_context: bool | None
    false_reuse_on_first_occurrence: bool | None
    errors_next_200: int
    eval_horizon: int
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    used_python: bool
    python_exec_count: int
    python_failure_count: int
    fallback_used: bool
    error: str | None
    raw_response: str
    python_traces: list[dict[str, Any]]
    model_version: str = ""


@dataclass(frozen=True)
class SelectorSummary:
    """Aggregated Experiment 1 metrics for one selector on a stream."""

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


def _evaluate_prequential(
    clf: Any,
    window_examples: list[StreamExample],
    eval_examples: list[StreamExample],
) -> int:
    # Train on the labeled selection window, then measure prequential errors on the next 200.
    for ex in window_examples:
        clf.learn_one(ex.features, ex.label)

    errors = 0
    for ex in eval_examples:
        pred = clf.predict_one(ex.features)
        if pred != ex.label:
            errors += 1
        clf.learn_one(ex.features, ex.label)
    return errors


def _trace_to_dict(trace: PythonExecutionTrace) -> dict[str, Any]:
    return asdict(trace)


def run_experiment1(
    stream: GeneratedStream,
    selectors: list[Selector],
    window_size: int = 32,
    eval_horizon: int = 200,
    history_sample_size: int = 32,
    classifier_factory: ClassifierFactory | None = None,
    existing_records: dict[tuple[str, int], DecisionLogRecord] | None = None,
    on_decision: Callable[[DecisionLogRecord], None] | None = None,
    progress_stream: TextIO | None = None,
) -> tuple[list[DecisionLogRecord], list[SelectorSummary]]:
    """Run Experiment 1 (oracle drift timing) across all selectors on the exact same stream.

    If `existing_records` maps `(selector_name, block_index)` to a previously completed
    `DecisionLogRecord`, that decision is reused without invoking `selector.select`.
    """
    if classifier_factory is None:
        default_lbl = stream.class_values[0] if stream.class_values else False
        classifier_factory = lambda: make_hoeffding_tree_classifier(default_label=default_lbl)

    cached = existing_records or {}
    records_by_block: dict[int, list[StreamExample]] = defaultdict(list)
    for rec in stream.records:
        records_by_block[rec.block_index].append(rec.example)

    snapshots: list[ClassifierSnapshot] = []
    seen_contexts: set[str] = set()
    decision_logs: list[DecisionLogRecord] = []

    total_drifts = max(0, len(stream.blocks) - 1)
    total_decisions = total_drifts * len(selectors)
    step_idx = 0
    if progress_stream is not None:
        progress_stream.write(
            f"[{stream.dataset_name} | seed={stream.seed} | w={window_size}] "
            f"{len(stream.blocks)} blocks ({total_drifts} drifts x {len(selectors)} selectors = {total_decisions} decisions)\n"
        )
        progress_stream.flush()

    for block in stream.blocks:
        block_examples = records_by_block[block.block_index]

        if block.block_index > 0:
            if len(block_examples) < window_size + eval_horizon:
                raise ValueError(
                    f"Block {block.block_index} has {len(block_examples)} examples, "
                    f"needs at least window_size + eval_horizon = {window_size + eval_horizon}"
                )

            pending_selectors = [
                sel for sel in selectors if (sel.name, block.block_index) not in cached
            ]

            window_examples = block_examples[:window_size]
            eval_examples = block_examples[window_size : window_size + eval_horizon]
            is_recurrence = block.context_id in seen_contexts

            request = None
            neutral_map: dict[str, ClassifierSnapshot] = {}
            if pending_selectors:
                shuffle_seed = stream.seed * 10_000 + block.block_index
                request, neutral_map = build_selection_request(
                    window_examples=window_examples,
                    snapshots=snapshots,
                    feature_names=stream.feature_names,
                    class_values=stream.class_values,
                    shuffle_seed=shuffle_seed,
                    categorical_features=stream.categorical_features,
                )

            for selector in selectors:
                step_idx += 1
                cache_key = (selector.name, block.block_index)
                if cache_key in cached:
                    cached_rec = cached[cache_key]
                    decision_logs.append(cached_rec)
                    if progress_stream is not None:
                        progress_stream.write(
                            f"  [{step_idx}/{total_decisions}] blk={block.block_index}/{total_drifts} "
                            f"{selector.name}: [cached] {cached_rec.action} (err200={cached_rec.errors_next_200})\n"
                        )
                        progress_stream.flush()
                    continue

                if progress_stream is not None:
                    progress_stream.write(
                        f"  [{step_idx}/{total_decisions}] blk={block.block_index}/{total_drifts} "
                        f"({len(snapshots)} cands) {selector.name} ... "
                    )
                    progress_stream.flush()

                assert request is not None
                decision = selector.select(request)

                if decision.action == "REUSE" and decision.chosen_neutral_id in neutral_map:
                    chosen_snap = neutral_map[decision.chosen_neutral_id]
                    active_clf = chosen_snap.classifier.frozen_copy()
                    chosen_snapshot_id: str | None = chosen_snap.snapshot_id
                    chosen_context: str | None = chosen_snap.context_id
                else:
                    active_clf = classifier_factory()
                    chosen_snapshot_id = None
                    chosen_context = None

                errors_200 = _evaluate_prequential(
                    active_clf,
                    window_examples=window_examples,
                    eval_examples=eval_examples,
                )

                recovered = (
                    (decision.action == "REUSE" and chosen_context == block.context_id)
                    if is_recurrence
                    else None
                )
                false_reuse = (
                    (decision.action == "REUSE")
                    if not is_recurrence
                    else None
                )

                record = DecisionLogRecord(
                    dataset=stream.dataset_name,
                    seed=stream.seed,
                    window_size=window_size,
                    selector_name=selector.name,
                    block_index=block.block_index,
                    true_context=block.context_id,
                    is_recurrence=is_recurrence,
                    num_candidates=len(snapshots),
                    action=decision.action,
                    chosen_neutral_id=decision.chosen_neutral_id,
                    chosen_snapshot_id=chosen_snapshot_id,
                    chosen_context=chosen_context,
                    recovered_same_context=recovered,
                    false_reuse_on_first_occurrence=false_reuse,
                    errors_next_200=errors_200,
                    eval_horizon=eval_horizon,
                    latency_ms=decision.latency_ms,
                    prompt_tokens=decision.prompt_tokens,
                    completion_tokens=decision.completion_tokens,
                    used_python=decision.used_python,
                    python_exec_count=len(decision.python_traces),
                    python_failure_count=sum(
                        1 for t in decision.python_traces if not t.success
                    ),
                    fallback_used=decision.fallback_used,
                    error=decision.error,
                    raw_response=decision.raw_response,
                    python_traces=[_trace_to_dict(t) for t in decision.python_traces],
                    model_version=decision.model_version,
                )
                decision_logs.append(record)
                if progress_stream is not None:
                    total_tok = record.prompt_tokens + record.completion_tokens
                    fb_tag = " [FALLBACK]" if record.fallback_used else ""
                    progress_stream.write(
                        f"{record.action} ({record.latency_ms:.0f}ms, py={record.python_exec_count}, "
                        f"tok={total_tok}, err200={record.errors_next_200}){fb_tag}\n"
                    )
                    progress_stream.flush()
                if on_decision is not None:
                    on_decision(record)

        # Train canonical end-of-block classifier so all selectors share identical snapshots.
        block_clf = classifier_factory()
        for ex in block_examples:
            block_clf.learn_one(ex.features, ex.label)

        history_samples = sample_stratified_history(
            block_examples,
            sample_size=history_sample_size,
            seed=stream.seed * 100 + block.block_index,
        )
        snapshots.append(
            ClassifierSnapshot(
                snapshot_id=f"block_{block.block_index}",
                block_index=block.block_index,
                context_id=block.context_id,
                classifier=block_clf.frozen_copy(),
                history_samples=history_samples,
            )
        )
        seen_contexts.add(block.context_id)

    summaries = summarize_experiment1(decision_logs, [s.name for s in selectors])
    return decision_logs, summaries


def summarize_experiment1(
    logs: list[DecisionLogRecord],
    selector_order: list[str] | None = None,
) -> list[SelectorSummary]:
    by_sel: dict[str, list[DecisionLogRecord]] = defaultdict(list)
    for rec in logs:
        by_sel[rec.selector_name].append(rec)

    names = selector_order if selector_order is not None else sorted(by_sel.keys())
    summaries: list[SelectorSummary] = []

    for name in names:
        recs = by_sel.get(name, [])
        if not recs:
            continue

        recurrences = [r for r in recs if r.is_recurrence]
        first_occs = [r for r in recs if not r.is_recurrence]
        rec_hits = sum(1 for r in recurrences if r.recovered_same_context)
        first_reuses = sum(1 for r in first_occs if r.false_reuse_on_first_occurrence)
        total_err = sum(r.errors_next_200 for r in recs)

        summaries.append(
            SelectorSummary(
                selector_name=name,
                total_decisions=len(recs),
                num_recurrences=len(recurrences),
                num_first_occurrences=len(first_occs),
                recurrence_recoveries=rec_hits,
                recurrence_recovery_rate=(rec_hits / len(recurrences)) if recurrences else 0.0,
                first_occurrence_reuses=first_reuses,
                total_errors_next_200=total_err,
                mean_errors_next_200=total_err / len(recs),
                mean_latency_ms=sum(r.latency_ms for r in recs) / len(recs),
                total_prompt_tokens=sum(r.prompt_tokens for r in recs),
                total_completion_tokens=sum(r.completion_tokens for r in recs),
                python_usage_rate=sum(1 for r in recs if r.used_python) / len(recs),
                total_python_execs=sum(r.python_exec_count for r in recs),
                total_python_failures=sum(r.python_failure_count for r in recs),
            )
        )

    return summaries
