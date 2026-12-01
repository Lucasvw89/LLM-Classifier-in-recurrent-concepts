from __future__ import annotations

from pathlib import Path

import pytest

from llm_drift_selector.eval.calibrate import (
    calibrate_dev_thresholds,
    load_calibrated_thresholds,
    save_calibrated_thresholds,
)
from llm_drift_selector.eval.multi_seed import run_experiment1_multi_seed
from llm_drift_selector.selectors.base import build_selection_request
from llm_drift_selector.selectors.baselines import (
    AlwaysNewSelector,
    BestRecentErrorSelector,
    StatisticalDistanceSelector,
)
from llm_drift_selector.streams.aqt import DEFAULT_AQT_PATH, build_aqt_stream
from llm_drift_selector.streams.seeds import DEV_SEEDS, TEST_SEEDS
from llm_drift_selector.streams.stagger import build_stagger_stream
from llm_drift_selector.types import ClassifierSnapshot, StreamExample
from llm_drift_selector.classifiers.base import make_hoeffding_tree_classifier


def test_statistical_distance_uses_categorical_tvd_on_stagger() -> None:
    clf = make_hoeffding_tree_classifier()
    # Same marginal P(X) could look close, but P(X|Y) differs cleanly across rules.
    hist_a = [
        StreamExample({"size": 0, "color": 0, "shape": 0}, True),
        StreamExample({"size": 0, "color": 0, "shape": 1}, True),
        StreamExample({"size": 2, "color": 1, "shape": 2}, False),
        StreamExample({"size": 1, "color": 2, "shape": 1}, False),
    ]
    hist_b = [
        StreamExample({"size": 2, "color": 1, "shape": 2}, True),
        StreamExample({"size": 1, "color": 1, "shape": 0}, True),
        StreamExample({"size": 0, "color": 0, "shape": 1}, False),
        StreamExample({"size": 0, "color": 2, "shape": 2}, False),
    ]
    window_a = [
        StreamExample({"size": 0, "color": 0, "shape": 2}, True),
        StreamExample({"size": 0, "color": 0, "shape": 0}, True),
        StreamExample({"size": 2, "color": 2, "shape": 1}, False),
        StreamExample({"size": 1, "color": 1, "shape": 2}, False),
    ]
    snaps = [
        ClassifierSnapshot("b0", 0, "A", clf.frozen_copy(), hist_a),
        ClassifierSnapshot("b1", 1, "B", clf.frozen_copy(), hist_b),
    ]
    req, neutral_map = build_selection_request(
        window_a,
        snaps,
        ["size", "color", "shape"],
        [False, True],
        shuffle_seed=99,
        categorical_features=("size", "color", "shape"),
    )
    sel = StatisticalDistanceSelector(novelty_threshold=0.5)
    scores = sel.score_candidates(req)
    best_id = min(scores, key=lambda k: scores[k])
    assert neutral_map[best_id].context_id == "A"


def test_dev_calibration_separates_stagger_and_persists_json(tmp_path: Path) -> None:
    thresholds_map, reports = calibrate_dev_thresholds(
        datasets=("STAGGER",),
        window_sizes=(32, 128),
        dev_seeds=DEV_SEEDS[:2],
        stagger_block_size=800,
    )
    assert "STAGGER" in thresholds_map
    assert "32" in thresholds_map["STAGGER"]
    assert "128" in thresholds_map["STAGGER"]
    assert len(reports) == 4

    for rep in reports:
        assert rep.recovery_rate == 1.0
        assert rep.false_reuse_rate == 0.0

    out_path = tmp_path / "calibrated.json"
    save_calibrated_thresholds(out_path, thresholds_map, reports, DEV_SEEDS[:2])
    loaded = load_calibrated_thresholds(out_path)
    assert loaded == thresholds_map


@pytest.mark.skipif(not DEFAULT_AQT_PATH.exists(), reason="AedesQuinx.csv not downloaded")
def test_aqt_calibration_and_window_128_execution() -> None:
    thresholds_map, reports = calibrate_dev_thresholds(
        datasets=("AQT",),
        window_sizes=(128,),
        dev_seeds=DEV_SEEDS[:2],
    )
    tau_err = thresholds_map["AQT"]["128"]["best_recent_error"]
    tau_dist = thresholds_map["AQT"]["128"]["statistical_distance"]
    assert 0.0 < tau_err < 1.0
    assert 0.0 < tau_dist < 1.0

    res = run_experiment1_multi_seed(
        dataset_name="AQT",
        split_name="test",
        seeds=TEST_SEEDS[:2],
        stream_builder=lambda s: build_aqt_stream(seed=s, repeats_per_context=2),
        selectors=[
            AlwaysNewSelector(),
            BestRecentErrorSelector(novelty_threshold=tau_err),
            StatisticalDistanceSelector(novelty_threshold=tau_dist),
        ],
        window_size=128,
        eval_horizon=200,
    )
    assert len(res.per_seed_rows) == 6
    assert all(r.window_size == 128 for r in res.decision_logs)
