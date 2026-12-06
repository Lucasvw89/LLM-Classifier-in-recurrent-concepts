from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from llm_drift_selector.classifiers.base import ClassifierFactory, make_hoeffding_tree_classifier
from llm_drift_selector.streams.stagger import GeneratedStream
from llm_drift_selector.types import FeatureDict, IncrementalClassifier


@dataclass(frozen=True)
class StepPrediction:
    """Single prequential step trace produced by a streaming adapter such as SELeCT."""

    step_idx: int
    y_true: Any
    y_pred: Any
    is_error: int
    active_state_id: int
    switched_state: bool


class NativeBayesianStateSelector:
    """Python 3.11 native Bayesian continuous state-selection baseline inspired by SELeCT.

    Maintains a repository of concept states, each with an online Hoeffding Tree and
    rolling per-feature Gaussian statistics, selecting states via posterior probability
    over recent observations with a Hoeffding-bound switching test.
    """

    def __init__(
        self,
        classifier_factory: ClassifierFactory,
        feature_names: Sequence[str],
        window_size: int = 50,
        stay_prior: float = 0.9,
        new_state_z_threshold: float = 3.0,
        switch_confidence: float = 0.05,
        grace_period: int = 100,
    ) -> None:
        self._factory = classifier_factory
        self._feature_names = list(feature_names)
        self._window_size = window_size
        self._stay_prior = stay_prior
        self._new_state_z_threshold = new_state_z_threshold
        self._switch_confidence = switch_confidence
        self._grace_period = grace_period

        self._states: dict[int, dict[str, Any]] = {}
        self._next_state_id = 0
        self._active_id = self._spawn_state()
        self._recent_x: deque[FeatureDict] = deque(maxlen=window_size)
        self._steps_in_active = 0

    def _spawn_state(self) -> int:
        sid = self._next_state_id
        self._next_state_id += 1
        self._states[sid] = {
            "clf": self._factory(),
            "n": 0,
            "mean": {f: 0.0 for f in self._feature_names},
            "m2": {f: 0.0 for f in self._feature_names},
        }
        return sid

    @staticmethod
    def _update_stats(state: dict[str, Any], x: FeatureDict) -> None:
        state["n"] += 1
        n = state["n"]
        for f, val in x.items():
            if f not in state["mean"] or not isinstance(val, (int, float)) or isinstance(val, bool):
                continue
            v = float(val)
            delta = v - state["mean"][f]
            state["mean"][f] += delta / n
            delta2 = v - state["mean"][f]
            state["m2"][f] += delta * delta2

    def _mean_abs_z(self, state: dict[str, Any], window: Sequence[FeatureDict]) -> float:
        n = state["n"]
        if n < 20 or not window:
            return 0.0
        total_z = 0.0
        count = 0
        inv_sqrt_w = 1.0 / math.sqrt(len(window))
        for f in self._feature_names:
            var = state["m2"][f] / max(1, n - 1)
            se = math.sqrt(max(var, 1e-6)) * inv_sqrt_w
            w_mean = sum(float(x[f]) for x in window) / len(window)
            total_z += abs(w_mean - state["mean"][f]) / se
            count += 1
        return total_z / max(1, count)

    def _state_log_likelihood(self, state: dict[str, Any], window: Sequence[FeatureDict]) -> float:
        z = self._mean_abs_z(state, window)
        return -0.5 * (z**2)

    def step(self, step_idx: int, x: FeatureDict, y_true: Any) -> StepPrediction:
        active_clf: IncrementalClassifier = self._states[self._active_id]["clf"]
        y_pred = active_clf.predict_one(x)
        is_error = int(y_pred != y_true)

        # Learn on active state and track recent observations
        active_clf.learn_one(x, y_true)
        self._update_stats(self._states[self._active_id], x)
        self._recent_x.append(x)
        self._steps_in_active += 1

        switched = False
        if (
            self._steps_in_active >= self._grace_period
            and len(self._recent_x) >= self._window_size
        ):
            window = list(self._recent_x)
            num_states = len(self._states)
            alt_prior = (1.0 - self._stay_prior) / max(1, num_states - 1)

            post_scores: dict[int, float] = {}
            z_scores: dict[int, float] = {}
            for sid, st in self._states.items():
                prior = self._stay_prior if sid == self._active_id else alt_prior
                ll = self._state_log_likelihood(st, window)
                post_scores[sid] = math.log(max(prior, 1e-9)) + ll
                z_scores[sid] = self._mean_abs_z(st, window)

            best_sid = max(post_scores, key=lambda k: post_scores[k])
            if z_scores[best_sid] > self._new_state_z_threshold and z_scores[self._active_id] > self._new_state_z_threshold:
                new_sid = self._spawn_state()
                self._active_id = new_sid
                self._steps_in_active = 0
                switched = True
            elif best_sid != self._active_id:
                # Hoeffding-style margin check before switching states
                diff = post_scores[best_sid] - post_scores[self._active_id]
                hoeffding_eps = math.sqrt(math.log(1.0 / self._switch_confidence) / (2.0 * len(window)))
                if diff > hoeffding_eps:
                    self._active_id = best_sid
                    self._steps_in_active = 0
                    switched = True

        return StepPrediction(
            step_idx=step_idx,
            y_true=y_true,
            y_pred=y_pred,
            is_error=is_error,
            active_state_id=self._active_id,
            switched_state=switched,
        )


def run_native_bayesian_select(stream: GeneratedStream) -> list[StepPrediction]:
    """Run NativeBayesianStateSelector in strict test-then-train mode over `stream`."""
    default_lbl = stream.class_values[0] if stream.class_values else False
    selector = NativeBayesianStateSelector(
        classifier_factory=lambda: make_hoeffding_tree_classifier(default_label=default_lbl),
        feature_names=stream.feature_names,
    )
    return [
        selector.step(idx, rec.example.features, rec.example.label)
        for idx, rec in enumerate(stream.records)
    ]


_EXTERNAL_SELECT_DRIVER = """\
import json
import sys
from pathlib import Path
import pandas as pd

select_repo = Path(sys.argv[1])
csv_path = Path(sys.argv[2])
out_path = Path(sys.argv[3])
seed = int(sys.argv[4])

sys.path.insert(0, str(select_repo))
from skmultiflow.data.data_stream import DataStream
from skmultiflow.trees import HoeffdingTreeClassifier
from SELeCT.Classifier.select_classifier import SELeCTClassifier

df = pd.read_csv(csv_path)
codes, uniques = pd.factorize(df["label"])
df["label"] = codes
stream = DataStream(df)

clf = SELeCTClassifier(
    learner=HoeffdingTreeClassifier,
    window_size=100,
    seed=seed,
)

prev_state = None
with out_path.open("w", encoding="utf-8") as f:
    step_idx = 0
    while stream.has_more_samples():
        X, y = stream.next_sample()
        y_pred_arr = clf.predict(X)
        y_pred_code = int(y_pred_arr[0]) if len(y_pred_arr) else 0
        y_true_code = int(y[0])
        clf.partial_fit(X, y, classes=list(range(len(uniques))))

        active_state = getattr(clf, "active_state", 0)
        try:
            state_int = int(active_state)
        except Exception:
            state_int = hash(str(active_state))
        switched = prev_state is not None and state_int != prev_state
        prev_state = state_int

        pred_lbl = str(uniques[y_pred_code]) if 0 <= y_pred_code < len(uniques) else str(y_pred_code)
        true_lbl = str(uniques[y_true_code]) if 0 <= y_true_code < len(uniques) else str(y_true_code)

        f.write(json.dumps({
            "step_idx": step_idx,
            "y_true": true_lbl,
            "y_pred": pred_lbl,
            "is_error": int(pred_lbl != true_lbl),
            "active_state_id": state_int,
            "switched_state": switched,
        }) + "\\n")
        step_idx += 1
"""


def run_external_official_select(
    stream: GeneratedStream,
    select_python: Path | str,
    select_repo: Path | str,
    timeout_sec: float = 600.0,
) -> list[StepPrediction]:
    """Execute the official BenHals/SELeCT repository in an isolated Python environment."""
    py_bin = Path(select_python)
    repo_dir = Path(select_repo)
    if not py_bin.exists():
        raise FileNotFoundError(f"SELeCT python executable not found: '{py_bin}'")
    if not repo_dir.exists():
        raise FileNotFoundError(f"SELeCT repository directory not found: '{repo_dir}'")

    with tempfile.TemporaryDirectory(prefix="select_bridge_") as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "stream.csv"
        driver_path = tmp / "driver.py"
        out_path = tmp / "predictions.jsonl"

        rows = []
        for rec in stream.records:
            row = {f: rec.example.features[f] for f in stream.feature_names}
            row["label"] = rec.example.label
            rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        driver_path.write_text(_EXTERNAL_SELECT_DRIVER, encoding="utf-8")

        proc = subprocess.run(
            [str(py_bin), str(driver_path), str(repo_dir), str(csv_path), str(out_path), str(stream.seed)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"External SELeCT runner failed (code={proc.returncode}):\n{proc.stderr}"
            )

        preds: list[StepPrediction] = []
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw = json.loads(line)
                    preds.append(StepPrediction(**raw))
        return preds
