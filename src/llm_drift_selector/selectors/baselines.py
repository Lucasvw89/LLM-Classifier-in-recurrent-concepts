from __future__ import annotations

import time
from collections import Counter
from typing import Any, Literal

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

    @staticmethod
    def score_candidates(request: SelectionRequest) -> dict[str, float]:
        """Return classification error rate on the current window for each candidate."""
        if not request.candidates or not request.window_examples:
            return {}
        y_true = [ex.label for ex in request.window_examples]
        scores: dict[str, float] = {}
        for cand in request.candidates:
            errors = sum(
                1 for yt, yp in zip(y_true, cand.window_predictions) if yt != yp
            )
            scores[cand.neutral_id] = errors / len(y_true)
        return scores

    def select(self, request: SelectionRequest) -> SelectionDecision:
        start = time.perf_counter()
        scores = self.score_candidates(request)
        if not scores:
            return SelectionDecision(action="NEW", chosen_neutral_id=None)

        best_id, best_err = min(scores.items(), key=lambda kv: kv[1])
        latency_ms = (time.perf_counter() - start) * 1000.0
        if best_err <= self.novelty_threshold:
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


def _is_numeric_values(values: list[Any]) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)


def _feature_distance(
    vals_a: list[Any],
    vals_b: list[Any],
    categorical: bool = False,
) -> float:
    if not vals_a or not vals_b:
        return 1.0
    if not categorical and _is_numeric_values(vals_a) and _is_numeric_values(vals_b):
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
    return 0.5 * sum(abs(counts_a[k] / n_a - counts_b[k] / n_b) for k in vocab)


def _marginal_feature_distance(
    examples_a: list[StreamExample],
    examples_b: list[StreamExample],
    feature_names: list[str],
    categorical_set: set[str],
) -> float:
    if not feature_names:
        return 1.0
    dists = [
        _feature_distance(
            [ex.features.get(fname) for ex in examples_a],
            [ex.features.get(fname) for ex in examples_b],
            categorical=(fname in categorical_set),
        )
        for fname in feature_names
    ]
    return float(sum(dists) / len(dists))


def _class_conditional_profile_distance(
    window: list[StreamExample],
    history: list[StreamExample],
    feature_names: list[str],
    categorical_set: set[str],
    prior_weight: float = 0.2,
) -> float:
    """Compare labeled training sample and labeled window via P(Y) + P(X | Y)."""
    if not window or not history:
        return 1.0

    w_labels = [ex.label for ex in window]
    h_labels = [ex.label for ex in history]
    d_prior = _feature_distance(w_labels, h_labels, categorical=True)

    classes = sorted(set(w_labels) | set(h_labels), key=str)
    per_class_dists: list[float] = []
    for cls in classes:
        w_cls = [ex for ex in window if ex.label == cls]
        h_cls = [ex for ex in history if ex.label == cls]
        if not w_cls or not h_cls:
            per_class_dists.append(1.0)
        else:
            per_class_dists.append(
                _marginal_feature_distance(w_cls, h_cls, feature_names, categorical_set)
            )

    mean_cond_dist = sum(per_class_dists) / len(per_class_dists)
    return float(prior_weight * d_prior + (1.0 - prior_weight) * mean_cond_dist)


class StatisticalDistanceSelector:
    """Baseline 3: pick candidate whose historical sample matches the current window profile."""

    def __init__(
        self,
        novelty_threshold: float = 0.25,
        profile_mode: Literal["class_conditional", "marginal_x"] = "class_conditional",
        name: str = "baseline_statistical_distance",
    ) -> None:
        self.novelty_threshold = novelty_threshold
        self.profile_mode = profile_mode
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def score_candidates(self, request: SelectionRequest) -> dict[str, float]:
        """Return statistical profile distance between each candidate's sample and current window."""
        if not request.candidates or not request.window_examples:
            return {}
        cat_set = set(request.categorical_features)
        scores: dict[str, float] = {}
        for cand in request.candidates:
            if self.profile_mode == "marginal_x":
                dist = _marginal_feature_distance(
                    request.window_examples,
                    cand.history_samples,
                    request.feature_names,
                    cat_set,
                )
            else:
                dist = _class_conditional_profile_distance(
                    request.window_examples,
                    cand.history_samples,
                    request.feature_names,
                    cat_set,
                )
            scores[cand.neutral_id] = dist
        return scores

    def select(self, request: SelectionRequest) -> SelectionDecision:
        start = time.perf_counter()
        scores = self.score_candidates(request)
        if not scores:
            return SelectionDecision(action="NEW", chosen_neutral_id=None)

        best_id, best_dist = min(scores.items(), key=lambda kv: kv[1])
        latency_ms = (time.perf_counter() - start) * 1000.0
        if best_dist <= self.novelty_threshold:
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
