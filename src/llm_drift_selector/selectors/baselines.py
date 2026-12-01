from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance

from llm_drift_selector.types import SelectionDecision, SelectionRequest, StreamExample


class AlwaysNewSelector:
    """Baseline 1: train a fresh classifier at every drift."""

    def __init__(self, name: str = "baseline_always_new") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def select(self, request: SelectionRequest) -> SelectionDecision:
        return SelectionDecision(action="NEW", chosen_neutral_id=None)


class BestRecentErrorSelector:
    """Baseline 2: pick candidate with lowest error on the labeled window, if below threshold."""

    def __init__(
        self,
        novelty_threshold: float = 0.25,
        name: str = "baseline_best_recent_error",
    ) -> None:
        self.novelty_threshold = novelty_threshold
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def select(self, request: SelectionRequest) -> SelectionDecision:
        start = time.perf_counter()
        if not request.candidates or not request.window_examples:
            return SelectionDecision(action="NEW", chosen_neutral_id=None)

        y_true = [ex.label for ex in request.window_examples]
        best_id: str | None = None
        best_err = float("inf")

        for cand in request.candidates:
            errors = sum(
                1 for yt, yp in zip(y_true, cand.window_predictions) if yt != yp
            )
            err_rate = errors / len(y_true)
            if err_rate < best_err:
                best_err = err_rate
                best_id = cand.neutral_id

        latency_ms = (time.perf_counter() - start) * 1000.0
        if best_id is not None and best_err <= self.novelty_threshold:
            return SelectionDecision(
                action="REUSE",
                chosen_neutral_id=best_id,
                raw_response=f"min_error={best_err:.4f}",
                latency_ms=latency_ms,
            )
        return SelectionDecision(
            action="NEW",
            chosen_neutral_id=None,
            raw_response=f"min_error={best_err:.4f} > threshold={self.novelty_threshold:.4f}",
            latency_ms=latency_ms,
        )


def _is_numeric(values: list[Any]) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)


def _feature_distance(vals_a: list[Any], vals_b: list[Any]) -> float:
    if not vals_a or not vals_b:
        return 1.0
    if _is_numeric(vals_a) and _is_numeric(vals_b):
        arr_a = np.asarray(vals_a, dtype=float)
        arr_b = np.asarray(vals_b, dtype=float)
        pooled_std = float(np.std(np.concatenate([arr_a, arr_b])))
        scale = pooled_std if pooled_std > 1e-8 else 1.0
        return float(wasserstein_distance(arr_a, arr_b) / scale)

    counts_a = Counter(vals_a)
    counts_b = Counter(vals_b)
    n_a = len(vals_a)
    n_b = len(vals_b)
    vocab = set(counts_a) | set(counts_b)
    # Total variation distance in [0, 1]
    return 0.5 * sum(abs(counts_a[k] / n_a - counts_b[k] / n_b) for k in vocab)


def _distribution_distance(
    window: list[StreamExample],
    history: list[StreamExample],
    feature_names: list[str],
) -> float:
    if not feature_names:
        return 1.0
    dists = []
    for fname in feature_names:
        w_vals = [ex.features.get(fname) for ex in window]
        h_vals = [ex.features.get(fname) for ex in history]
        dists.append(_feature_distance(w_vals, h_vals))
    return float(sum(dists) / len(dists))


class StatisticalDistanceSelector:
    """Baseline 3: pick candidate whose historical sample is closest to the current window."""

    def __init__(
        self,
        novelty_threshold: float = 0.25,
        name: str = "baseline_statistical_distance",
    ) -> None:
        self.novelty_threshold = novelty_threshold
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def select(self, request: SelectionRequest) -> SelectionDecision:
        start = time.perf_counter()
        if not request.candidates or not request.window_examples:
            return SelectionDecision(action="NEW", chosen_neutral_id=None)

        best_id: str | None = None
        best_dist = float("inf")
        for cand in request.candidates:
            dist = _distribution_distance(
                request.window_examples,
                cand.history_samples,
                request.feature_names,
            )
            if dist < best_dist:
                best_dist = dist
                best_id = cand.neutral_id

        latency_ms = (time.perf_counter() - start) * 1000.0
        if best_id is not None and best_dist <= self.novelty_threshold:
            return SelectionDecision(
                action="REUSE",
                chosen_neutral_id=best_id,
                raw_response=f"min_dist={best_dist:.4f}",
                latency_ms=latency_ms,
            )
        return SelectionDecision(
            action="NEW",
            chosen_neutral_id=None,
            raw_response=f"min_dist={best_dist:.4f} > threshold={self.novelty_threshold:.4f}",
            latency_ms=latency_ms,
        )
