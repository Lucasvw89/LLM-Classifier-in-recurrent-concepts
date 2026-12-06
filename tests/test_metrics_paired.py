from __future__ import annotations

from pathlib import Path

from llm_drift_selector.eval.experiment1 import DecisionLogRecord
from llm_drift_selector.eval.multi_seed import (
    MultiSeedResult,
    PerSeedSummaryRow,
    aggregate_multi_seed_rows,
    build_per_seed_rows_from_logs,
)
from llm_drift_selector.eval.paired import (
    compute_paired_differences,
    discover_comparison_pairs,
    load_logs_from_run_dirs,
)
from llm_drift_selector.logging_utils import append_decision_jsonl, save_multi_seed_artifacts


def _make_row(
    seed: int,
    sel: str,
    recov: float,
    false_reuses: int,
    err200: float,
    lat: float,
    tok_per_dec: float,
    py_rate: float,
) -> PerSeedSummaryRow:
    return PerSeedSummaryRow(
        dataset="AQT",
        split="test",
        seed=seed,
        window_size=32,
        selector_name=sel,
        total_decisions=11,
        num_recurrences=6,
        num_first_occurrences=5,
        recurrence_recoveries=int(round(recov * 6)),
        recurrence_recovery_rate=recov,
        first_occurrence_reuses=false_reuses,
        total_errors_next_200=int(round(err200 * 11)),
        mean_errors_next_200=err200,
        mean_latency_ms=lat,
        total_prompt_tokens=int(tok_per_dec * 10),
        total_completion_tokens=int(tok_per_dec),
        python_usage_rate=py_rate,
        total_python_execs=int(py_rate * 11),
        total_python_failures=0,
        mean_tokens_per_decision=tok_per_dec,
        mean_python_execs_per_decision=py_rate,
    )


def test_discover_and_compute_paired_differences() -> None:
    names = [
        "baseline_always_new",
        "qwen3_direct",
        "qwen3_python",
        "gpt6_direct",
        "gpt6_python",
    ]
    pairs = discover_comparison_pairs(names)
    pair_keys = {(t, a, b) for t, a, b in pairs}
    assert ("python_vs_direct", "qwen3_python", "qwen3_direct") in pair_keys
    assert ("python_vs_direct", "gpt6_python", "gpt6_direct") in pair_keys
    assert ("model_vs_model", "qwen3_direct", "gpt6_direct") in pair_keys
    assert ("model_vs_model", "qwen3_python", "gpt6_python") in pair_keys
    assert ("llm_vs_baseline", "gpt6_python", "baseline_always_new") in pair_keys

    rows = [
        _make_row(1, "baseline_always_new", 0.0, 0, 42.0, 0.1, 0.0, 0.0),
        _make_row(2, "baseline_always_new", 0.0, 0, 44.0, 0.1, 0.0, 0.0),
        _make_row(1, "qwen3_direct", 0.5, 2, 40.0, 1000.0, 15000.0, 0.0),
        _make_row(2, "qwen3_direct", 0.5, 1, 41.0, 1200.0, 16000.0, 0.0),
        _make_row(1, "qwen3_python", 0.833333, 1, 35.0, 3000.0, 35000.0, 1.0),
        _make_row(2, "qwen3_python", 0.666667, 0, 37.0, 3400.0, 37000.0, 1.0),
    ]
    paired = compute_paired_differences(rows)
    py_vs_dir = [p for p in paired if p.comparison_type == "python_vs_direct"][0]
    assert py_vs_dir.num_paired_seeds == 2
    assert py_vs_dir.seeds == [1, 2]
    assert abs(py_vs_dir.mean_diff_errors_next_200 - (-4.5)) < 1e-6
    assert abs(py_vs_dir.mean_diff_first_occurrence_reuses - (-1.0)) < 1e-6
    assert abs(py_vs_dir.mean_diff_tokens_per_decision - 20500.0) < 1e-6
    assert py_vs_dir.mean_diff_recovery_rate > 0.2


def test_cross_run_log_merge_and_outcome_breakdown(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    def _rec(seed: int, sel: str, blk: int, act: str, chosen: str | None, err: int, py_exec: int = 0, py_fail: int = 0) -> DecisionLogRecord:
        return DecisionLogRecord(
            dataset="AQT",
            seed=seed,
            window_size=32,
            selector_name=sel,
            block_index=blk,
            true_context="T1" if blk == 2 else "T2",
            is_recurrence=(blk == 2),
            num_candidates=blk,
            action=act,
            chosen_neutral_id="cand_0001" if act == "REUSE" else None,
            chosen_snapshot_id="block_0" if act == "REUSE" else None,
            chosen_context=chosen,
            recovered_same_context=(blk == 2 and chosen == "T1") if blk == 2 else None,
            false_reuse_on_first_occurrence=(blk == 1 and act == "REUSE") if blk == 1 else None,
            errors_next_200=err,
            eval_horizon=200,
            latency_ms=100.0 if "direct" in sel else 300.0,
            prompt_tokens=1000,
            completion_tokens=50,
            used_python=(py_exec > 0),
            python_exec_count=py_exec,
            python_failure_count=py_fail,
            fallback_used=False,
            error=None,
            raw_response="{}",
            python_traces=[],
            model_version="test-model",
        )

    append_decision_jsonl(dir_a / "decisions.jsonl", _rec(1, "m_direct", 1, "NEW", None, 40))
    append_decision_jsonl(dir_a / "decisions.jsonl", _rec(1, "m_direct", 2, "REUSE", "T3", 80))
    append_decision_jsonl(dir_b / "decisions.jsonl", _rec(1, "m_python", 1, "NEW", None, 40, py_exec=2, py_fail=1))
    append_decision_jsonl(dir_b / "decisions.jsonl", _rec(1, "m_python", 2, "REUSE", "T1", 20, py_exec=1, py_fail=0))

    merged = load_logs_from_run_dirs([dir_a, dir_b])
    assert len(merged) == 4
    per_seed = build_per_seed_rows_from_logs(merged, split_name="test")
    agg = aggregate_multi_seed_rows(per_seed, decision_logs=merged)
    paired = compute_paired_differences(per_seed)

    by_sel = {a.selector_name: a for a in agg}
    assert by_sel["m_direct"].mean_errors_new_classifier == 40.0
    assert by_sel["m_direct"].mean_errors_wrong_context == 80.0
    assert by_sel["m_direct"].mean_errors_same_context is None

    assert by_sel["m_python"].mean_errors_same_context == 20.0
    assert by_sel["m_python"].total_python_execs == 3
    assert by_sel["m_python"].total_python_failures == 1
    assert abs(by_sel["m_python"].python_failure_rate - (1 / 3)) < 1e-6

    out_dir = tmp_path / "out"
    save_multi_seed_artifacts(
        output_dir=out_dir,
        config={"test": True},
        result=MultiSeedResult(merged, per_seed, agg, paired),
    )
    assert (out_dir / "paired_differences.csv").exists()
    assert (out_dir / "paired_differences.json").exists()
