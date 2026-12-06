from __future__ import annotations

from pathlib import Path

import pytest

from llm_drift_selector.eval.detectors import ADWINErrorDetector, TwoWindowZTestDetector
from llm_drift_selector.eval.experiment2 import (
    calibrate_exp2_adwin,
    run_experiment2_multi_seed,
    run_experiment2_selector,
    save_exp2_calibration,
)
from llm_drift_selector.eval.report import export_run_report
from llm_drift_selector.eval.select_runner import run_native_bayesian_select
from llm_drift_selector.logging_utils import save_exp2_artifacts
from llm_drift_selector.selectors.baselines import (
    AlwaysNewSelector,
    BestRecentErrorSelector,
)
from llm_drift_selector.selectors.llm_client import MockLLMClient
from llm_drift_selector.selectors.llm_selector import LLMSelector
from llm_drift_selector.streams.aqt import DEFAULT_AQT_PATH, build_aqt_stream
from llm_drift_selector.streams.seeds import DEV_SEEDS
from llm_drift_selector.streams.stagger import build_stagger_stream


def test_error_rate_drift_detectors_fire_after_regime_shift() -> None:
    for det in [
        ADWINErrorDetector(delta=0.05, clock=8, grace_period=20),
        TwoWindowZTestDetector(window_size=40, alpha=0.01, step=5),
    ]:
        fired_early = any(det.update(0) for _ in range(100))
        assert fired_early is False
        fired_late = any(det.update(1) for _ in range(120))
        assert fired_late is True
        det.reset()
        assert any(det.update(0) for _ in range(60)) is False


def test_native_bayesian_select_runs_test_then_train() -> None:
    stream = build_stagger_stream(sequence=["A", "B", "A"], block_size=250, seed=7)
    steps = run_native_bayesian_select(stream)
    assert len(steps) == len(stream.records)
    acc = sum(1 for s in steps if s.is_error == 0) / len(steps)
    assert acc > 0.65


def test_experiment2_full_stream_with_mock_llm_and_report_export(tmp_path: Path) -> None:
    mock = MockLLMClient(reuse_error_threshold=0.25)
    selectors = [
        AlwaysNewSelector(),
        BestRecentErrorSelector(novelty_threshold=0.20),
        LLMSelector(client=mock, name="mock_direct", allow_python=False),
        LLMSelector(client=mock, name="mock_python", allow_python=True, max_python_execs=4),
    ]

    res = run_experiment2_multi_seed(
        seeds=[42, 43],
        stream_builder=lambda s: build_stagger_stream(sequence=["A", "B", "A"], block_size=300, seed=s),
        selectors=selectors,
        split_name="dev",
        window_size=32,
        eval_horizon=200,
        detector_factory=lambda: ADWINErrorDetector(delta=0.05, clock=8, grace_period=20),
        include_native_select=True,
        checkpoint_dir=tmp_path / "exp2_run",
    )

    # 5 systems (4 selectors + select_bayesian_native) * 2 seeds = 10 per-seed rows
    assert len(res.per_seed_rows) == 10
    assert len(res.aggregated) == 5
    assert any(p.comparison_type == "vs_select" for p in res.paired_differences)
    assert any(p.comparison_type == "python_vs_direct" for p in res.paired_differences)

    by_sys = {a.selector_name: a for a in res.aggregated}
    assert by_sys["mock_direct"].mean_prequential_accuracy > 0.70
    assert by_sys["mock_python"].mean_prequential_accuracy > 0.70
    assert by_sys["mock_python"].mean_python_usage_rate == 1.0

    # Verify resume skips recomputing already saved per-seed rows
    res_resume = run_experiment2_multi_seed(
        seeds=[42, 43],
        stream_builder=lambda s: build_stagger_stream(sequence=["A", "B", "A"], block_size=300, seed=s),
        selectors=selectors,
        split_name="dev",
        window_size=32,
        eval_horizon=200,
        detector_factory=lambda: ADWINErrorDetector(delta=0.05, clock=8, grace_period=20),
        include_native_select=True,
        checkpoint_dir=tmp_path / "exp2_run",
    )
    assert len(res_resume.per_seed_rows) == 10

    save_exp2_artifacts(tmp_path / "exp2_run", config={"experiment": 2}, result=res)
    md_path, tex_path = export_run_report(tmp_path / "exp2_run")
    assert md_path.exists() and "Experiment 2" in md_path.read_text(encoding="utf-8")
    assert tex_path.exists() and "\\toprule" in tex_path.read_text(encoding="utf-8")


@pytest.mark.skipif(not DEFAULT_AQT_PATH.exists(), reason="AedesQuinx.csv not downloaded")
def test_experiment2_aqt_calibration_and_single_seed(tmp_path: Path) -> None:
    best_delta, candidates = calibrate_exp2_adwin(
        dev_seeds=DEV_SEEDS[:1],
        deltas=(0.01, 0.05),
        window_size=32,
    )
    assert best_delta in (0.01, 0.05)
    assert len(candidates) == 2
    cal_path = save_exp2_calibration(tmp_path / "exp2_cal.json", best_delta, candidates, DEV_SEEDS[:1])
    assert cal_path.exists()

    stream = build_aqt_stream(seed=101, repeats_per_context=2)
    row, decs = run_experiment2_selector(
        stream=stream,
        selector=AlwaysNewSelector(),
        split_name="dev",
        window_size=32,
        detector_factory=lambda: ADWINErrorDetector(delta=best_delta, clock=16),
    )
    assert row.total_observations == 24000
    assert row.num_real_drifts == 11
    assert 0.5 < row.prequential_accuracy < 1.0
    assert len(decs) == row.num_decisions_triggered
