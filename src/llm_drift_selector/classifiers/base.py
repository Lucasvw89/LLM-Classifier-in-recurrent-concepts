from __future__ import annotations

import copy
import random
from collections import defaultdict
from typing import Any, Callable

from river import tree

from llm_drift_selector.types import FeatureDict, IncrementalClassifier, StreamExample


class RiverClassifierAdapter:
    """Adapter around a River online classifier with safe deep-copy snapshots."""

    def __init__(self, model: Any | None = None, default_label: Any = False) -> None:
        self._model = model if model is not None else tree.HoeffdingTreeClassifier()
        self._default_label = default_label

    def predict_one(self, x: FeatureDict) -> Any:
        pred = self._model.predict_one(x)
        return self._default_label if pred is None else pred

    def learn_one(self, x: FeatureDict, y: Any) -> None:
        self._model.learn_one(x, y)

    def frozen_copy(self) -> RiverClassifierAdapter:
        return copy.deepcopy(self)


def make_hoeffding_tree_classifier(default_label: Any = False) -> IncrementalClassifier:
    """Create a fresh Hoeffding Tree incremental classifier."""
    return RiverClassifierAdapter(
        model=tree.HoeffdingTreeClassifier(),
        default_label=default_label,
    )


ClassifierFactory = Callable[[], IncrementalClassifier]


def sample_stratified_history(
    examples: list[StreamExample],
    sample_size: int = 32,
    seed: int = 0,
) -> list[StreamExample]:
    """Sample up to `sample_size` examples while preserving class balance."""
    if sample_size <= 0 or not examples:
        return []
    if len(examples) <= sample_size:
        return list(examples)

    rng = random.Random(seed)
    by_label: dict[Any, list[StreamExample]] = defaultdict(list)
    for ex in examples:
        by_label[ex.label].append(ex)

    labels = sorted(by_label.keys(), key=lambda v: str(v))
    for lbl in labels:
        rng.shuffle(by_label[lbl])

    selected: list[StreamExample] = []
    # Round-robin stratified take
    idx = 0
    while len(selected) < sample_size:
        progressed = False
        for lbl in labels:
            bucket = by_label[lbl]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= sample_size:
                    break
        if not progressed:
            break
        idx += 1

    rng.shuffle(selected)
    return selected
