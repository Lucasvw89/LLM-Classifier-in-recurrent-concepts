from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Sequence, TextIO

import numpy as np

from llm_drift_selector.classifiers.base import (
    ClassifierFactory,
    make_hoeffding_tree_classifier,
    sample_stratified_history,
)
from llm_drift_selector.eval.detectors import (
    ADWINErrorDetector,
    DriftDetector,
    TwoWindowZTestDetector,
)
from llm_drift_selector.eval.paired import discover_comparison_pairs
from llm_drift_selector.eval.select_runner import (
    StepPrediction,
    run_external_official_select,
    run_native_bayesian_select,
)
from llm_drift_selector.selectors.base import Selector, build_selection_request
from llm_drift_selector.streams.aqt import build_aqt_stream
from llm_drift_selector.streams.seeds import DEV_SEEDS
from llm_drift_selector.streams.stagger import GeneratedStream
from llm_drift_selector.types import ClassifierSnapshot, PythonExecutionTrace, StreamExample


DEFAULT_EXP2_CALIBRATION_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "calibrated_exp2.json"
)


@dataclass(frozen=True)
class Exp2DecisionRecord:
    """Audit record for a single drift-triggered selector decision in Experiment 2."""

    dataset: str
    seed: int
    window_size: int
    selector_name: str
    decision_index: int
    t_alarm: int
    t_decision: int
    true_context_at_alarm: str
    true_context_at_decision: str
    num_candidates: int
    action: str
    chosen_neutral_id: str | None
    chosen_context: str | None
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
class Exp2PerSeedRow:
    """Experiment 2 full-stream metrics for one system on a single seed."""

    dataset: str
    split: str
    seed: int
    window_size: int
    selector_name: str
    total_observations: int
    total_errors: int
    prequential_accuracy: float
    num_real_drifts: int
    num_detected_drifts: int
    num_missed_drifts: int
    num_false_alarms: int
    num_decisions_triggered: int
    total_errors_200_post_real_drift: int
    mean_errors_200_post_real_drift: float
    mean_detection_delay: float | None
    median_detection_delay: float | None
    mean_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    mean_tokens_per_decision: float
    python_usage_rate: float
    total_python_execs: int
    total_python_failures: int


@dataclass(frozen=True)
class Exp2MultiSeedSummary:
    """Aggregated Experiment 2 metrics across seeds."""

    dataset: str
    split: str
    window_size: int
    num_seeds: int
    selector_name: str
    mean_prequential_accuracy: float
    std_prequential_accuracy: float
    iqr_prequential_accuracy: float
    mean_errors_200_post_real_drift: float
    std_errors_200_post_real_drift: float
    iqr_errors_200_post_real_drift: float
    mean_detection_delay: float | None
    std_detection_delay: float | None
    mean_detected_drift_rate: float
    mean_false_alarms: float
    mean_decisions_triggered: float
    mean_latency_ms: float
    mean_tokens_per_decision: float
    total_prompt_tokens: int
    total_completion_tokens: int
    mean_python_usage_rate: float
    total_python_execs: int
    total_python_failures: int


@dataclass(frozen=True)
class Exp2PairedRow:
    """Paired per-seed difference (selector_a - selector_b) for Experiment 2."""

    dataset: str
    split: str
    window_size: int
    comparison_type: str
    selector_a: str
    selector_b: str
    num_paired_seeds: int
    seeds: list[int]
    mean_diff_prequential_accuracy: float
    std_diff_prequential_accuracy: float
    iqr_diff_prequential_accuracy: float
    mean_diff_errors_200_post_real_drift: float
    std_diff_errors_200_post_real_drift: float
    iqr_diff_errors_200_post_real_drift: float
    mean_diff_detection_delay: float | None
    std_diff_detection_delay: float | None
    mean_diff_latency_ms: float
    mean_diff_tokens_per_decision: float


@dataclass(frozen=True)
class Exp2Result:
    """Combined outputs for Experiment 2 across all systems and seeds."""

    decision_logs: list[Exp2DecisionRecord]
    per_seed_rows: list[Exp2PerSeedRow]
    aggregated: list[Exp2MultiSeedSummary]
    paired_differences: list[Exp2PairedRow] = field(default_factory=list)


def _block_spans(stream: GeneratedStream) -> list[tuple[int, str, int, int]]:
    spans: list[tuple[int, str, int, int]] = []
    if not stream.records:
        return spans
    cur_blk = stream.records[0].block_index
    cur_ctx = stream.records[0].context_id
    start = 0
    for idx, rec in enumerate(stream.records):
        if rec.block_index != cur_blk:
            spans.append((cur_blk, cur_ctx, start, idx))
            cur_blk = rec.block_index
            cur_ctx = rec.context_id
            start = idx
    spans.append((cur_blk, cur_ctx, start, len(stream.records)))
    return spans


def _score_stream_errors(
    stream: GeneratedStream,
    errors: list[int],
    alarm_indices: list[int],
    eval_horizon: int,
) -> dict[str, Any]:
    spans = _block_spans(stream)
    real_drifts = spans[1:]  # block 0 is initial concept

    errs_200_list: list[int] = []
    delays: list[int] = []
    missed = 0
    false_alarms = sum(1 for a in alarm_indices if spans and a < spans[0][3])

    for _, _, start_idx, end_idx in real_drifts:
        horizon_end = min(start_idx + eval_horizon, len(errors))
        errs_200_list.append(sum(errors[start_idx:horizon_end]))

        in_block_alarms = [a for a in alarm_indices if start_idx <= a < end_idx]
        if in_block_alarms:
            first_alarm = in_block_alarms[0]
            delays.append(first_alarm - start_idx)
            false_alarms += max(0, len(in_block_alarms) - 1)
        else:
            missed += 1

    total_obs = len(errors)
    total_err = sum(errors)
    return {
        "total_observations": total_obs,
        "total_errors": total_err,
        "prequential_accuracy": (1.0 - total_err / total_obs) if total_obs else 0.0,
        "num_real_drifts": len(real_drifts),
        "num_detected_drifts": len(delays),
        "num_missed_drifts": missed,
        "num_false_alarms": false_alarms,
        "total_errors_200_post_real_drift": sum(errs_200_list),
        "mean_errors_200_post_real_drift": float(np.mean(errs_200_list)) if errs_200_list else 0.0,
        "mean_detection_delay": float(np.mean(delays)) if delays else None,
        "median_detection_delay": float(np.median(delays)) if delays else None,
    }


def make_detector(
    detector_type: Literal["adwin", "ztest"] = "adwin",
    adwin_delta: float = 0.05,
    adwin_clock: int = 16,
    ztest_window: int = 100,
    ztest_alpha: float = 0.01,
) -> DriftDetector:
    if detector_type == "ztest":
        return TwoWindowZTestDetector(window_size=ztest_window, alpha=ztest_alpha)
    return ADWINErrorDetector(delta=adwin_delta, clock=adwin_clock)


def run_experiment2_selector(
    stream: GeneratedStream,
    selector: Selector,
    split_name: str = "test",
    window_size: int = 32,
    eval_horizon: int = 200,
    history_sample_size: int = 32,
    tail_discard: int = 100,
    clean_checkpoint_interval: int = 100,
    detector_factory: Callable[[], DriftDetector] | None = None,
    classifier_factory: ClassifierFactory | None = None,
) -> tuple[Exp2PerSeedRow, list[Exp2DecisionRecord]]:
    """Run one selector in non-oracle full-stream Experiment 2 mode."""
    default_lbl = stream.class_values[0] if stream.class_values else False
    clf_factory = classifier_factory or (
        lambda: make_hoeffding_tree_classifier(default_label=default_lbl)
    )
    det_factory = detector_factory or (lambda: ADWINErrorDetector(delta=0.05))

    detector = det_factory()
    active_clf = clf_factory()
    last_clean_clf = None

    snapshots: list[ClassifierSnapshot] = []
    stable_buffer: deque[StreamExample] = deque(maxlen=2000)
    collection_buffer: list[StreamExample] = []

    collecting = False
    t_alarm = -1
    ctx_at_alarm = ""
    steps_in_stable = 0

    errors: list[int] = []
    alarm_indices: list[int] = []
    decisions: list[Exp2DecisionRecord] = []

    for t, rec in enumerate(stream.records):
        ex = rec.example
        pred = active_clf.predict_one(ex.features)
        err = int(pred != ex.label)
        errors.append(err)

        # Active classifier always learns test-then-train, including while collecting.
        active_clf.learn_one(ex.features, ex.label)

        if not collecting:
            stable_buffer.append(ex)
            steps_in_stable += 1
            if steps_in_stable % clean_checkpoint_interval == 0:
                last_clean_clf = active_clf.frozen_copy()

            if detector.update(err):
                collecting = True
                t_alarm = t
                ctx_at_alarm = rec.context_id
                alarm_indices.append(t)
                collection_buffer = []

                buf_list = list(stable_buffer)
                if len(buf_list) > tail_discard + 20:
                    clean_examples = buf_list[:-tail_discard]
                else:
                    clean_examples = buf_list

                snap_clf = (
                    last_clean_clf.frozen_copy()
                    if last_clean_clf is not None
                    else active_clf.frozen_copy()
                )
                hist = sample_stratified_history(
                    clean_examples,
                    sample_size=history_sample_size,
                    seed=stream.seed * 1000 + len(snapshots),
                )
                snapshots.append(
                    ClassifierSnapshot(
                        snapshot_id=f"seg_{len(snapshots)}",
                        block_index=len(snapshots),
                        context_id=rec.context_id,
                        classifier=snap_clf,
                        history_samples=hist,
                    )
                )
        else:
            collection_buffer.append(ex)
            if len(collection_buffer) >= window_size:
                request, neutral_map = build_selection_request(
                    window_examples=collection_buffer,
                    snapshots=snapshots,
                    feature_names=stream.feature_names,
                    class_values=stream.class_values,
                    shuffle_seed=stream.seed * 100_000 + t,
                    categorical_features=stream.categorical_features,
                )
                decision = selector.select(request)

                if decision.action == "REUSE" and decision.chosen_neutral_id in neutral_map:
                    chosen_snap = neutral_map[decision.chosen_neutral_id]
                    active_clf = chosen_snap.classifier.frozen_copy()
                    chosen_ctx: str | None = chosen_snap.context_id
                else:
                    active_clf = clf_factory()
                    chosen_ctx = None

                for w_ex in collection_buffer:
                    active_clf.learn_one(w_ex.features, w_ex.label)

                decisions.append(
                    Exp2DecisionRecord(
                        dataset=stream.dataset_name,
                        seed=stream.seed,
                        window_size=window_size,
                        selector_name=selector.name,
                        decision_index=len(decisions),
                        t_alarm=t_alarm,
                        t_decision=t,
                        true_context_at_alarm=ctx_at_alarm,
                        true_context_at_decision=rec.context_id,
                        num_candidates=len(snapshots),
                        action=decision.action,
                        chosen_neutral_id=decision.chosen_neutral_id,
                        chosen_context=chosen_ctx,
                        latency_ms=decision.latency_ms,
                        prompt_tokens=decision.prompt_tokens,
                        completion_tokens=decision.completion_tokens,
                        used_python=decision.used_python,
                        python_exec_count=len(decision.python_traces),
                        python_failure_count=sum(
                            1 for tr in decision.python_traces if not tr.success
                        ),
                        fallback_used=decision.fallback_used,
                        error=decision.error,
                        raw_response=decision.raw_response,
                        python_traces=[asdict(tr) for tr in decision.python_traces],
                        model_version=decision.model_version,
                    )
                )

                collecting = False
                detector.reset()
                stable_buffer = deque(collection_buffer, maxlen=2000)
                last_clean_clf = None
                steps_in_stable = len(collection_buffer)

    scored = _score_stream_errors(stream, errors, alarm_indices, eval_horizon=eval_horizon)
    n_dec = len(decisions)
    tot_prompt = sum(d.prompt_tokens for d in decisions)
    tot_comp = sum(d.completion_tokens for d in decisions)

    row = Exp2PerSeedRow(
        dataset=stream.dataset_name,
        split=split_name,
        seed=stream.seed,
        window_size=window_size,
        selector_name=selector.name,
        total_observations=scored["total_observations"],
        total_errors=scored["total_errors"],
        prequential_accuracy=scored["prequential_accuracy"],
        num_real_drifts=scored["num_real_drifts"],
        num_detected_drifts=scored["num_detected_drifts"],
        num_missed_drifts=scored["num_missed_drifts"],
        num_false_alarms=scored["num_false_alarms"],
        num_decisions_triggered=n_dec,
        total_errors_200_post_real_drift=scored["total_errors_200_post_real_drift"],
        mean_errors_200_post_real_drift=scored["mean_errors_200_post_real_drift"],
        mean_detection_delay=scored["mean_detection_delay"],
        median_detection_delay=scored["median_detection_delay"],
        mean_latency_ms=(sum(d.latency_ms for d in decisions) / n_dec) if n_dec else 0.0,
        total_prompt_tokens=tot_prompt,
        total_completion_tokens=tot_comp,
        mean_tokens_per_decision=((tot_prompt + tot_comp) / n_dec) if n_dec else 0.0,
        python_usage_rate=(sum(1 for d in decisions if d.used_python) / n_dec) if n_dec else 0.0,
        total_python_execs=sum(d.python_exec_count for d in decisions),
        total_python_failures=sum(d.python_failure_count for d in decisions),
    )
    return row, decisions


def score_step_predictions_exp2(
    stream: GeneratedStream,
    steps: list[StepPrediction],
    selector_name: str,
    split_name: str = "test",
    window_size: int = 32,
    eval_horizon: int = 200,
) -> Exp2PerSeedRow:
    """Convert step-by-step SELeCT predictions into Exp2PerSeedRow."""
    errors = [s.is_error for s in steps]
    alarm_indices = [s.step_idx for s in steps if s.switched_state]
    scored = _score_stream_errors(stream, errors, alarm_indices, eval_horizon=eval_horizon)
    return Exp2PerSeedRow(
        dataset=stream.dataset_name,
        split=split_name,
        seed=stream.seed,
        window_size=window_size,
        selector_name=selector_name,
        total_observations=scored["total_observations"],
        total_errors=scored["total_errors"],
        prequential_accuracy=scored["prequential_accuracy"],
        num_real_drifts=scored["num_real_drifts"],
        num_detected_drifts=scored["num_detected_drifts"],
        num_missed_drifts=scored["num_missed_drifts"],
        num_false_alarms=scored["num_false_alarms"],
        num_decisions_triggered=len(alarm_indices),
        total_errors_200_post_real_drift=scored["total_errors_200_post_real_drift"],
        mean_errors_200_post_real_drift=scored["mean_errors_200_post_real_drift"],
        mean_detection_delay=scored["mean_detection_delay"],
        median_detection_delay=scored["median_detection_delay"],
        mean_latency_ms=0.0,
        total_prompt_tokens=0,
        total_completion_tokens=0,
        mean_tokens_per_decision=0.0,
        python_usage_rate=0.0,
        total_python_execs=0,
        total_python_failures=0,
    )


def _iqr(arr: np.ndarray) -> float:
    q25, q75 = np.percentile(arr, [25, 75])
    return float(q75 - q25)


def aggregate_exp2_rows(
    rows: Sequence[Exp2PerSeedRow],
    selector_order: list[str] | None = None,
) -> list[Exp2MultiSeedSummary]:
    by_group: dict[tuple[str, str, int, str], list[Exp2PerSeedRow]] = defaultdict(list)
    seen_groups: list[tuple[str, str, int]] = []
    seen_sels: list[str] = []

    for r in rows:
        gkey = (r.dataset, r.split, r.window_size)
        if gkey not in seen_groups:
            seen_groups.append(gkey)
        if r.selector_name not in seen_sels:
            seen_sels.append(r.selector_name)
        by_group[(r.dataset, r.split, r.window_size, r.selector_name)].append(r)

    names = selector_order if selector_order is not None else sorted(seen_sels)
    summaries: list[Exp2MultiSeedSummary] = []

    for dataset, split, window_size in seen_groups:
        for name in names:
            group = by_group.get((dataset, split, window_size, name), [])
            if not group:
                continue
            accs = np.asarray([r.prequential_accuracy for r in group], dtype=float)
            errs = np.asarray([r.mean_errors_200_post_real_drift for r in group], dtype=float)
            delays = [r.mean_detection_delay for r in group if r.mean_detection_delay is not None]
            ddof = 1 if len(group) > 1 else 0
            delay_arr = np.asarray(delays, dtype=float) if delays else None
            delay_ddof = 1 if len(delays) > 1 else 0

            summaries.append(
                Exp2MultiSeedSummary(
                    dataset=dataset,
                    split=split,
                    window_size=window_size,
                    num_seeds=len(group),
                    selector_name=name,
                    mean_prequential_accuracy=float(np.mean(accs)),
                    std_prequential_accuracy=float(np.std(accs, ddof=ddof)),
                    iqr_prequential_accuracy=_iqr(accs),
                    mean_errors_200_post_real_drift=float(np.mean(errs)),
                    std_errors_200_post_real_drift=float(np.std(errs, ddof=ddof)),
                    iqr_errors_200_post_real_drift=_iqr(errs),
                    mean_detection_delay=float(np.mean(delay_arr)) if delay_arr is not None else None,
                    std_detection_delay=float(np.std(delay_arr, ddof=delay_ddof)) if delay_arr is not None else None,
                    mean_detected_drift_rate=float(
                        np.mean([r.num_detected_drifts / max(1, r.num_real_drifts) for r in group])
                    ),
                    mean_false_alarms=float(np.mean([r.num_false_alarms for r in group])),
                    mean_decisions_triggered=float(np.mean([r.num_decisions_triggered for r in group])),
                    mean_latency_ms=float(np.mean([r.mean_latency_ms for r in group])),
                    mean_tokens_per_decision=float(np.mean([r.mean_tokens_per_decision for r in group])),
                    total_prompt_tokens=sum(r.total_prompt_tokens for r in group),
                    total_completion_tokens=sum(r.total_completion_tokens for r in group),
                    mean_python_usage_rate=float(np.mean([r.python_usage_rate for r in group])),
                    total_python_execs=sum(r.total_python_execs for r in group),
                    total_python_failures=sum(r.total_python_failures for r in group),
                )
            )
    return summaries


def compute_exp2_paired_differences(
    per_seed_rows: Sequence[Exp2PerSeedRow],
    pairs: Sequence[tuple[str, str]] | None = None,
) -> list[Exp2PairedRow]:
    grouped: dict[tuple[str, str, int], list[Exp2PerSeedRow]] = defaultdict(list)
    for row in per_seed_rows:
        grouped[(row.dataset, row.split, row.window_size)].append(row)

    results: list[Exp2PairedRow] = []
    for (dataset, split, window_size), group_rows in sorted(grouped.items()):
        by_sel_seed: dict[str, dict[int, Exp2PerSeedRow]] = defaultdict(dict)
        sel_order: list[str] = []
        for r in group_rows:
            if r.selector_name not in by_sel_seed:
                sel_order.append(r.selector_name)
            by_sel_seed[r.selector_name][r.seed] = r

        if pairs is not None:
            pair_specs = [("custom", a, b) for a, b in pairs]
        else:
            pair_specs = discover_comparison_pairs(sel_order)
            # Also add explicit <baseline_or_llm> minus select_* comparisons (deduped).
            select_names = [n for n in sel_order if n.startswith("select_")]
            non_select = [n for n in sel_order if not n.startswith("select_")]
            seen = {(a, b) for _, a, b in pair_specs}
            for a in non_select:
                for s_name in select_names:
                    if (a, s_name) not in seen and (s_name, a) not in seen:
                        seen.add((a, s_name))
                        pair_specs.append(("vs_select", a, s_name))

        for comp_type, sel_a, sel_b in pair_specs:
            if sel_a not in by_sel_seed or sel_b not in by_sel_seed:
                continue
            common_seeds = sorted(set(by_sel_seed[sel_a]) & set(by_sel_seed[sel_b]))
            if not common_seeds:
                continue

            d_acc, d_err, d_delay, d_lat, d_tok = [], [], [], [], []
            for sd in common_seeds:
                ra = by_sel_seed[sel_a][sd]
                rb = by_sel_seed[sel_b][sd]
                d_acc.append(ra.prequential_accuracy - rb.prequential_accuracy)
                d_err.append(ra.mean_errors_200_post_real_drift - rb.mean_errors_200_post_real_drift)
                d_lat.append(ra.mean_latency_ms - rb.mean_latency_ms)
                d_tok.append(ra.mean_tokens_per_decision - rb.mean_tokens_per_decision)
                if ra.mean_detection_delay is not None and rb.mean_detection_delay is not None:
                    d_delay.append(ra.mean_detection_delay - rb.mean_detection_delay)

            acc_arr = np.asarray(d_acc, dtype=float)
            err_arr = np.asarray(d_err, dtype=float)
            ddof = 1 if len(common_seeds) > 1 else 0
            delay_arr = np.asarray(d_delay, dtype=float) if d_delay else None
            delay_ddof = 1 if len(d_delay) > 1 else 0

            results.append(
                Exp2PairedRow(
                    dataset=dataset,
                    split=split,
                    window_size=window_size,
                    comparison_type=comp_type,
                    selector_a=sel_a,
                    selector_b=sel_b,
                    num_paired_seeds=len(common_seeds),
                    seeds=common_seeds,
                    mean_diff_prequential_accuracy=float(np.mean(acc_arr)),
                    std_diff_prequential_accuracy=float(np.std(acc_arr, ddof=ddof)),
                    iqr_diff_prequential_accuracy=_iqr(acc_arr),
                    mean_diff_errors_200_post_real_drift=float(np.mean(err_arr)),
                    std_diff_errors_200_post_real_drift=float(np.std(err_arr, ddof=ddof)),
                    iqr_diff_errors_200_post_real_drift=_iqr(err_arr),
                    mean_diff_detection_delay=float(np.mean(delay_arr)) if delay_arr is not None else None,
                    std_diff_detection_delay=float(np.std(delay_arr, ddof=delay_ddof)) if delay_arr is not None else None,
                    mean_diff_latency_ms=float(np.mean(d_lat)),
                    mean_diff_tokens_per_decision=float(np.mean(d_tok)),
                )
            )
    return results


def _append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(obj)) + "\n")
        f.flush()


def _load_exp2_checkpoints(
    checkpoint_dir: Path,
    dataset_name: str,
    window_size: int,
) -> tuple[dict[tuple[int, str], Exp2PerSeedRow], list[Exp2DecisionRecord]]:
    per_seed_map: dict[tuple[int, str], Exp2PerSeedRow] = {}
    decisions: list[Exp2DecisionRecord] = []

    p_rows = checkpoint_dir / "exp2_per_seed.jsonl"
    if p_rows.exists():
        for line in p_rows.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw = json.loads(line)
                if raw["dataset"] == dataset_name and raw["window_size"] == window_size:
                    row = Exp2PerSeedRow(**raw)
                    per_seed_map[(row.seed, row.selector_name)] = row

    p_dec = checkpoint_dir / "exp2_decisions.jsonl"
    if p_dec.exists():
        for line in p_dec.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw = json.loads(line)
                raw.setdefault("model_version", "")
                if raw["dataset"] == dataset_name and raw["window_size"] == window_size:
                    decisions.append(Exp2DecisionRecord(**raw))

    return per_seed_map, decisions


def run_experiment2_multi_seed(
    seeds: Sequence[int],
    stream_builder: Callable[[int], GeneratedStream],
    selectors: list[Selector],
    split_name: str = "test",
    window_size: int = 32,
    eval_horizon: int = 200,
    history_sample_size: int = 32,
    detector_factory: Callable[[], DriftDetector] | None = None,
    classifier_factory: ClassifierFactory | None = None,
    include_native_select: bool = True,
    select_python: Path | str | None = None,
    select_repo: Path | str | None = None,
    checkpoint_dir: Path | None = None,
    progress_stream: TextIO | None = None,
) -> Exp2Result:
    """Run Experiment 2 across multiple seeds on identical AQT streams."""
    if not seeds:
        raise ValueError("seeds must be non-empty")

    cached_rows: dict[tuple[int, str], Exp2PerSeedRow] = {}
    all_decisions: list[Exp2DecisionRecord] = []
    sample_stream = stream_builder(seeds[0])
    ds_name = sample_stream.dataset_name
    if checkpoint_dir is not None:
        cached_rows, cached_decs = _load_exp2_checkpoints(checkpoint_dir, ds_name, window_size)
        all_decisions.extend(cached_decs)

    per_seed_rows: list[Exp2PerSeedRow] = []
    system_names = [s.name for s in selectors]
    if include_native_select:
        system_names.append("select_bayesian_native")
    if select_python and select_repo:
        system_names.append("select_official")

    for seed_idx, seed in enumerate(seeds, start=1):
        stream = stream_builder(seed)
        if progress_stream is not None:
            progress_stream.write(
                f"\n=== Exp2 Seed {seed_idx}/{len(seeds)} (seed={seed}, dataset={stream.dataset_name}, "
                f"w={window_size}, obs={len(stream.records)}) ===\n"
            )
            progress_stream.flush()

        for sel in selectors:
            if (seed, sel.name) in cached_rows:
                row = cached_rows[(seed, sel.name)]
                per_seed_rows.append(row)
                if progress_stream is not None:
                    progress_stream.write(
                        f"  {sel.name}: [cached] acc={row.prequential_accuracy:.3f}, "
                        f"err200={row.mean_errors_200_post_real_drift:.1f}\n"
                    )
                    progress_stream.flush()
                continue

            if progress_stream is not None:
                progress_stream.write(f"  {sel.name} ... ")
                progress_stream.flush()

            row, decs = run_experiment2_selector(
                stream=stream,
                selector=sel,
                split_name=split_name,
                window_size=window_size,
                eval_horizon=eval_horizon,
                history_sample_size=history_sample_size,
                detector_factory=detector_factory,
                classifier_factory=classifier_factory,
            )
            per_seed_rows.append(row)
            all_decisions.extend(decs)
            if checkpoint_dir is not None:
                _append_jsonl(checkpoint_dir / "exp2_per_seed.jsonl", row)
                for d in decs:
                    _append_jsonl(checkpoint_dir / "exp2_decisions.jsonl", d)
            if progress_stream is not None:
                delay_s = f"{row.mean_detection_delay:.1f}" if row.mean_detection_delay is not None else "n/a"
                progress_stream.write(
                    f"acc={row.prequential_accuracy:.3f}, err200={row.mean_errors_200_post_real_drift:.1f}, "
                    f"delay={delay_s}, det={row.num_detected_drifts}/{row.num_real_drifts}, "
                    f"fa={row.num_false_alarms}, trig={row.num_decisions_triggered}\n"
                )
                progress_stream.flush()

        if include_native_select:
            name = "select_bayesian_native"
            if (seed, name) in cached_rows:
                row = cached_rows[(seed, name)]
            else:
                if progress_stream is not None:
                    progress_stream.write(f"  {name} ... ")
                    progress_stream.flush()
                steps = run_native_bayesian_select(stream)
                row = score_step_predictions_exp2(
                    stream, steps, selector_name=name, split_name=split_name,
                    window_size=window_size, eval_horizon=eval_horizon,
                )
                if checkpoint_dir is not None:
                    _append_jsonl(checkpoint_dir / "exp2_per_seed.jsonl", row)
                if progress_stream is not None:
                    delay_s = f"{row.mean_detection_delay:.1f}" if row.mean_detection_delay is not None else "n/a"
                    progress_stream.write(
                        f"acc={row.prequential_accuracy:.3f}, err200={row.mean_errors_200_post_real_drift:.1f}, "
                        f"delay={delay_s}, switches={row.num_decisions_triggered}\n"
                    )
                    progress_stream.flush()
            per_seed_rows.append(row)

        if select_python and select_repo:
            name = "select_official"
            if (seed, name) in cached_rows:
                row = cached_rows[(seed, name)]
            else:
                if progress_stream is not None:
                    progress_stream.write(f"  {name} ... ")
                    progress_stream.flush()
                steps = run_external_official_select(stream, select_python=select_python, select_repo=select_repo)
                row = score_step_predictions_exp2(
                    stream, steps, selector_name=name, split_name=split_name,
                    window_size=window_size, eval_horizon=eval_horizon,
                )
                if checkpoint_dir is not None:
                    _append_jsonl(checkpoint_dir / "exp2_per_seed.jsonl", row)
                if progress_stream is not None:
                    progress_stream.write(
                        f"acc={row.prequential_accuracy:.3f}, err200={row.mean_errors_200_post_real_drift:.1f}\n"
                    )
                    progress_stream.flush()
            per_seed_rows.append(row)

    aggregated = aggregate_exp2_rows(per_seed_rows, selector_order=system_names)
    paired = compute_exp2_paired_differences(per_seed_rows)
    return Exp2Result(
        decision_logs=all_decisions,
        per_seed_rows=per_seed_rows,
        aggregated=aggregated,
        paired_differences=paired,
    )


def calibrate_exp2_adwin(
    dev_seeds: Sequence[int] = DEV_SEEDS,
    deltas: Sequence[float] = (0.002, 0.01, 0.02, 0.05, 0.1),
    window_size: int = 32,
    aqt_path: Path | str | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    """Calibrate ADWIN delta on AQT development seeds using BestRecentError."""
    from llm_drift_selector.selectors.baselines import AlwaysNewSelector

    selector = AlwaysNewSelector()
    candidates: list[dict[str, Any]] = []
    best_score: tuple[float, float, float] | None = None
    best_delta = float(deltas[0])

    for delta in deltas:
        rows = []
        for seed in dev_seeds:
            st = build_aqt_stream(seed=seed, csv_path=aqt_path)
            row, _ = run_experiment2_selector(
                stream=st,
                selector=selector,
                split_name="dev",
                window_size=window_size,
                detector_factory=lambda _d=delta: ADWINErrorDetector(delta=_d, clock=16),
            )
            rows.append(row)

        mean_acc = float(np.mean([r.prequential_accuracy for r in rows]))
        mean_err200 = float(np.mean([r.mean_errors_200_post_real_drift for r in rows]))
        mean_det = float(np.mean([r.num_detected_drifts / max(1, r.num_real_drifts) for r in rows]))
        mean_fa = float(np.mean([r.num_false_alarms for r in rows]))
        delays = [r.mean_detection_delay for r in rows if r.mean_detection_delay is not None]
        mean_delay = float(np.mean(delays)) if delays else None

        candidates.append(
            {
                "delta": float(delta),
                "mean_prequential_accuracy": mean_acc,
                "mean_errors_200_post_real_drift": mean_err200,
                "mean_detected_drift_rate": mean_det,
                "mean_false_alarms": mean_fa,
                "mean_detection_delay": mean_delay,
            }
        )
        obj = (round(-mean_err200, 6), round(mean_acc, 6), round(-mean_fa, 6))
        if best_score is None or obj > best_score:
            best_score = obj
            best_delta = float(delta)

    return best_delta, candidates


def save_exp2_calibration(
    path: Path,
    adwin_delta: float,
    candidates: list[dict[str, Any]],
    dev_seeds: Sequence[int],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dev_seeds": list(dev_seeds),
        "adwin_delta": adwin_delta,
        "candidates": candidates,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_exp2_calibration(path: Path | str = DEFAULT_EXP2_CALIBRATION_PATH) -> float:
    p = Path(path)
    if not p.exists():
        return 0.05
    data = json.loads(p.read_text(encoding="utf-8"))
    return float(data.get("adwin_delta", 0.05))
