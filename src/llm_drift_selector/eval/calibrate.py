from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from llm_drift_selector.classifiers.base import (
    ClassifierFactory,
    make_hoeffding_tree_classifier,
    sample_stratified_history,
)
from llm_drift_selector.eval.experiment1 import _evaluate_prequential
from llm_drift_selector.selectors.base import build_selection_request
from llm_drift_selector.selectors.baselines import (
    BestRecentErrorSelector,
    StatisticalDistanceSelector,
)
from llm_drift_selector.streams.aqt import build_aqt_stream
from llm_drift_selector.streams.seeds import DEV_SEEDS
from llm_drift_selector.streams.stagger import GeneratedStream, build_stagger_stream
from llm_drift_selector.types import ClassifierSnapshot, StreamExample


DEFAULT_THRESHOLDS_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "calibrated_thresholds.json"
)


@dataclass(frozen=True)
class _DevEpisode:
    """Precomputed drift episode on a development sequence for fast threshold search."""

    is_recurrence: bool
    best_err_score: float
    best_err_matches_context: bool
    best_err_errors_200: int
    best_dist_score: float
    best_dist_matches_context: bool
    best_dist_errors_200: int
    new_errors_200: int


@dataclass(frozen=True)
class ThresholdCalibrationReport:
    """Calibration output for one (dataset, window_size, selector) triple."""

    dataset: str
    window_size: int
    selector_key: str
    threshold: float
    f1_score: float
    recovery_rate: float
    false_reuse_rate: float
    mean_errors_next_200: float
    num_episodes: int
    num_recurrences: int
    num_first_occurrences: int


def _collect_dev_episodes(
    seeds: Sequence[int],
    stream_builder: Callable[[int], GeneratedStream],
    window_size: int,
    eval_horizon: int = 200,
    history_sample_size: int = 32,
    classifier_factory: ClassifierFactory | None = None,
) -> list[_DevEpisode]:
    err_selector = BestRecentErrorSelector()
    dist_selector = StatisticalDistanceSelector()
    episodes: list[_DevEpisode] = []

    for seed in seeds:
        stream = stream_builder(seed)
        factory = classifier_factory or (
            lambda _lbl=stream.class_values[0]: make_hoeffding_tree_classifier(default_label=_lbl)
        )

        by_block: dict[int, list[StreamExample]] = defaultdict(list)
        for rec in stream.records:
            by_block[rec.block_index].append(rec.example)

        snapshots: list[ClassifierSnapshot] = []
        seen_contexts: set[str] = set()

        for block in stream.blocks:
            examples = by_block[block.block_index]
            if block.block_index > 0:
                window_ex = examples[:window_size]
                eval_ex = examples[window_size : window_size + eval_horizon]
                is_rec = block.context_id in seen_contexts

                request, neutral_map = build_selection_request(
                    window_examples=window_ex,
                    snapshots=snapshots,
                    feature_names=stream.feature_names,
                    class_values=stream.class_values,
                    shuffle_seed=seed * 10_000 + block.block_index,
                    categorical_features=stream.categorical_features,
                )

                err_scores = err_selector.score_candidates(request)
                dist_scores = dist_selector.score_candidates(request)

                best_err_id, best_err_val = min(err_scores.items(), key=lambda kv: kv[1])
                best_dist_id, best_dist_val = min(dist_scores.items(), key=lambda kv: kv[1])

                err_snap = neutral_map[best_err_id]
                dist_snap = neutral_map[best_dist_id]

                err_200 = _evaluate_prequential(
                    err_snap.classifier.frozen_copy(), window_ex, eval_ex
                )
                dist_200 = _evaluate_prequential(
                    dist_snap.classifier.frozen_copy(), window_ex, eval_ex
                )
                new_200 = _evaluate_prequential(factory(), window_ex, eval_ex)

                episodes.append(
                    _DevEpisode(
                        is_recurrence=is_rec,
                        best_err_score=best_err_val,
                        best_err_matches_context=(err_snap.context_id == block.context_id),
                        best_err_errors_200=err_200,
                        best_dist_score=best_dist_val,
                        best_dist_matches_context=(dist_snap.context_id == block.context_id),
                        best_dist_errors_200=dist_200,
                        new_errors_200=new_200,
                    )
                )

            block_clf = factory()
            for ex in examples:
                block_clf.learn_one(ex.features, ex.label)

            snapshots.append(
                ClassifierSnapshot(
                    snapshot_id=f"block_{block.block_index}",
                    block_index=block.block_index,
                    context_id=block.context_id,
                    classifier=block_clf.frozen_copy(),
                    history_samples=sample_stratified_history(
                        examples,
                        sample_size=history_sample_size,
                        seed=seed * 100 + block.block_index,
                    ),
                )
            )
            seen_contexts.add(block.context_id)

    return episodes


def _candidate_thresholds(scores: list[float]) -> list[float]:
    unique = sorted(set(scores))
    if not unique:
        return [0.0]
    candidates = [max(0.0, unique[0] - 1e-4)]
    for i in range(len(unique) - 1):
        candidates.append(0.5 * (unique[i] + unique[i + 1]))
    candidates.append(unique[-1] + 1e-4)
    return candidates


def _calibrate_single_metric(
    dataset: str,
    window_size: int,
    selector_key: str,
    episodes: list[_DevEpisode],
    score_fn: Callable[[_DevEpisode], tuple[float, bool, int]],
) -> ThresholdCalibrationReport:
    scores = [score_fn(ep)[0] for ep in episodes]
    thresholds = _candidate_thresholds(scores)

    num_rec = sum(1 for ep in episodes if ep.is_recurrence)
    num_first = len(episodes) - num_rec

    best_obj: tuple[float, float, float] | None = None
    best_stats: tuple[float, float, float, float] | None = None
    plateau: list[float] = []

    for tau in thresholds:
        tp = 0
        total_reuses = 0
        first_reuses = 0
        total_err = 0

        for ep in episodes:
            score, matches_ctx, reuse_err = score_fn(ep)
            reused = score <= tau
            if reused:
                total_reuses += 1
                total_err += reuse_err
                if ep.is_recurrence and matches_ctx:
                    tp += 1
                if not ep.is_recurrence:
                    first_reuses += 1
            else:
                total_err += ep.new_errors_200

        precision = (tp / total_reuses) if total_reuses > 0 else 0.0
        recall = (tp / num_rec) if num_rec > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        false_reuse_rate = (first_reuses / num_first) if num_first > 0 else 0.0
        mean_err = total_err / len(episodes)

        # Maximize F1 of exact recovery vs reuse precision, then minimize Err@200 and false reuse.
        obj = (round(f1, 6), round(-mean_err, 6), round(-false_reuse_rate, 6))
        if best_obj is None or obj > best_obj:
            best_obj = obj
            best_stats = (f1, recall, false_reuse_rate, mean_err)
            plateau = [tau]
        elif obj == best_obj:
            plateau.append(tau)

    assert best_stats is not None and plateau
    # Midpoint of optimal plateau maximizes margin on unseen test streams.
    chosen_tau = 0.5 * (plateau[0] + plateau[-1])
    f1, recall, false_reuse_rate, mean_err = best_stats
    return ThresholdCalibrationReport(
        dataset=dataset,
        window_size=window_size,
        selector_key=selector_key,
        threshold=round(float(chosen_tau), 6),
        f1_score=float(f1),
        recovery_rate=float(recall),
        false_reuse_rate=float(false_reuse_rate),
        mean_errors_next_200=float(mean_err),
        num_episodes=len(episodes),
        num_recurrences=num_rec,
        num_first_occurrences=num_first,
    )


def calibrate_dev_thresholds(
    datasets: Sequence[str] = ("STAGGER", "AQT"),
    window_sizes: Sequence[int] = (32, 128),
    dev_seeds: Sequence[int] = DEV_SEEDS,
    stagger_block_size: int = 5000,
    aqt_path: Path | str | None = None,
    aqt_repeats: int = 2,
    aqt_ref_block_size: int = 4000,
    aqt_include_wbf: bool = False,
    eval_horizon: int = 200,
    history_sample_size: int = 32,
) -> tuple[dict[str, dict[str, dict[str, float]]], list[ThresholdCalibrationReport]]:
    """Calibrate novelty thresholds on development seeds only."""
    thresholds_map: dict[str, dict[str, dict[str, float]]] = {}
    reports: list[ThresholdCalibrationReport] = []

    for ds in datasets:
        ds_upper = ds.upper()
        if ds_upper == "STAGGER":
            builder: Callable[[int], GeneratedStream] = (
                lambda s, _bs=stagger_block_size: build_stagger_stream(seed=s, block_size=_bs)
            )
        elif ds_upper == "AQT":
            builder = lambda s: build_aqt_stream(
                seed=s,
                csv_path=aqt_path,
                repeats_per_context=aqt_repeats,
                reference_block_size=aqt_ref_block_size,
                include_wbf=aqt_include_wbf,
            )
        else:
            raise ValueError(f"Unsupported dataset for calibration: {ds}")

        thresholds_map[ds_upper] = {}
        for w in window_sizes:
            episodes = _collect_dev_episodes(
                seeds=dev_seeds,
                stream_builder=builder,
                window_size=w,
                eval_horizon=eval_horizon,
                history_sample_size=history_sample_size,
            )
            rep_err = _calibrate_single_metric(
                dataset=ds_upper,
                window_size=w,
                selector_key="best_recent_error",
                episodes=episodes,
                score_fn=lambda ep: (ep.best_err_score, ep.best_err_matches_context, ep.best_err_errors_200),
            )
            rep_dist = _calibrate_single_metric(
                dataset=ds_upper,
                window_size=w,
                selector_key="statistical_distance",
                episodes=episodes,
                score_fn=lambda ep: (ep.best_dist_score, ep.best_dist_matches_context, ep.best_dist_errors_200),
            )
            reports.extend([rep_err, rep_dist])
            thresholds_map[ds_upper][str(w)] = {
                "best_recent_error": rep_err.threshold,
                "statistical_distance": rep_dist.threshold,
            }

    return thresholds_map, reports


def save_calibrated_thresholds(
    path: Path,
    thresholds_map: dict[str, dict[str, dict[str, float]]],
    reports: list[ThresholdCalibrationReport],
    dev_seeds: Sequence[int],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dev_seeds": list(dev_seeds),
        "thresholds": thresholds_map,
        "reports": [asdict(r) for r in reports],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_calibrated_thresholds(
    path: Path | str = DEFAULT_THRESHOLDS_PATH,
) -> dict[str, dict[str, dict[str, float]]]:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return dict(data.get("thresholds", {}))
