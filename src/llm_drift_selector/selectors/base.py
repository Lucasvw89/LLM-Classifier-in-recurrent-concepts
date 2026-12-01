from __future__ import annotations

import random
from typing import Any, Protocol

from llm_drift_selector.types import (
    CandidateView,
    ClassifierSnapshot,
    SelectionDecision,
    SelectionRequest,
    StreamExample,
)


class Selector(Protocol):
    """Interface implemented by baselines and LLM selectors."""

    @property
    def name(self) -> str:
        ...

    def select(self, request: SelectionRequest) -> SelectionDecision:
        ...


def build_selection_request(
    window_examples: list[StreamExample],
    snapshots: list[ClassifierSnapshot],
    feature_names: list[str],
    class_values: list[Any],
    shuffle_seed: int,
    categorical_features: tuple[str, ...] = (),
) -> tuple[SelectionRequest, dict[str, ClassifierSnapshot]]:
    """Create a context-blind SelectionRequest with randomized neutral candidate IDs.

    Returns the SelectionRequest (safe to pass to selectors) and a private lookup
    table `neutral_id -> ClassifierSnapshot` for evaluator use only.
    """
    rng = random.Random(shuffle_seed)
    indices = list(range(len(snapshots)))
    rng.shuffle(indices)

    candidates: list[CandidateView] = []
    neutral_map: dict[str, ClassifierSnapshot] = {}

    used_ids: set[str] = set()
    for idx in indices:
        snap = snapshots[idx]
        while True:
            token = f"cand_{rng.randrange(0x1000, 0xFFFF):04x}"
            if token not in used_ids:
                used_ids.add(token)
                break

        preds = [snap.classifier.predict_one(ex.features) for ex in window_examples]
        candidates.append(
            CandidateView(
                neutral_id=token,
                history_samples=list(snap.history_samples),
                window_predictions=preds,
            )
        )
        neutral_map[token] = snap

    request = SelectionRequest(
        window_examples=list(window_examples),
        candidates=candidates,
        feature_names=list(feature_names),
        class_values=list(class_values),
        categorical_features=tuple(categorical_features),
    )
    return request, neutral_map
