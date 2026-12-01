from __future__ import annotations

from llm_drift_selector.classifiers.base import make_hoeffding_tree_classifier
from llm_drift_selector.eval.experiment1 import run_experiment1
from llm_drift_selector.sandbox.python_runner import run_python_in_sandbox
from llm_drift_selector.selectors.base import build_selection_request
from llm_drift_selector.selectors.baselines import (
    AlwaysNewSelector,
    BestRecentErrorSelector,
    StatisticalDistanceSelector,
)
from llm_drift_selector.selectors.llm_client import LLMResponse, MockLLMClient
from llm_drift_selector.selectors.llm_selector import LLMSelector
from llm_drift_selector.selectors.prompts import build_selection_messages
from llm_drift_selector.streams.stagger import build_stagger_stream
from llm_drift_selector.types import ClassifierSnapshot, StreamExample


def test_stagger_stream_determinism_and_structure() -> None:
    s1 = build_stagger_stream(sequence=["A", "B", "A", "C", "B"], block_size=300, seed=7)
    s2 = build_stagger_stream(sequence=["A", "B", "A", "C", "B"], block_size=300, seed=7)

    assert len(s1.blocks) == 5
    assert len(s1.records) == 1500
    assert s1.records == s2.records
    # Block 0 and Block 2 share rule A but should yield distinct stream slices.
    b0 = [r.example for r in s1.records if r.block_index == 0]
    b2 = [r.example for r in s1.records if r.block_index == 2]
    assert b0 != b2


def test_selection_request_hides_context_and_randomizes_ids() -> None:
    clf = make_hoeffding_tree_classifier()
    window = [StreamExample(features={"size": "small", "color": "red", "shape": "circle"}, label=True)]
    snaps = [
        ClassifierSnapshot(
            snapshot_id=f"block_{i}",
            block_index=i,
            context_id="A" if i == 0 else "B",
            classifier=clf.frozen_copy(),
            history_samples=window,
        )
        for i in range(4)
    ]

    req1, map1 = build_selection_request(window, snaps, ["size", "color", "shape"], [False, True], shuffle_seed=1)
    req2, map2 = build_selection_request(window, snaps, ["size", "color", "shape"], [False, True], shuffle_seed=2)

    assert [c.neutral_id for c in req1.candidates] != [c.neutral_id for c in req2.candidates]
    assert all(c.neutral_id.startswith("cand_") for c in req1.candidates)
    assert set(map1.keys()) == {c.neutral_id for c in req1.candidates}

    msgs = build_selection_messages(req1, allow_python=True)
    full_prompt = msgs[0]["content"] + msgs[1]["content"]
    assert "block_0" not in full_prompt
    assert "context" not in full_prompt.lower() or "current concept" in full_prompt.lower()


def test_python_sandbox_executes_and_respects_timeout() -> None:
    clf = make_hoeffding_tree_classifier()
    window = [
        StreamExample(features={"size": "small", "color": "red", "shape": "circle"}, label=True),
        StreamExample(features={"size": "large", "color": "blue", "shape": "square"}, label=False),
    ]
    snaps = [
        ClassifierSnapshot("b0", 0, "A", clf.frozen_copy(), window),
    ]
    req, _ = build_selection_request(window, snaps, ["size", "color", "shape"], [False, True], shuffle_seed=10)

    ok_trace = run_python_in_sandbox(
        "print(len(window_df), list(history_dfs.keys()))",
        request=req,
        iteration=1,
        timeout_sec=5.0,
    )
    assert ok_trace.success is True
    assert "2" in ok_trace.stdout

    timeout_trace = run_python_in_sandbox(
        "import time; time.sleep(2.0)",
        request=req,
        iteration=2,
        timeout_sec=0.2,
    )
    assert timeout_trace.success is False
    assert timeout_trace.timed_out is True


def test_llm_selector_enforces_max_4_python_execs() -> None:
    class AlwaysPythonClient:
        def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
            if any("Do NOT emit PYTHON" in m["content"] for m in messages):
                return LLMResponse(text='{"action": "NEW", "reason": "forced final"}')
            return LLMResponse(text='{"action": "PYTHON", "code": "print(1 + 1)", "reason": "loop"}')

    clf = make_hoeffding_tree_classifier()
    window = [StreamExample(features={"size": "small", "color": "red", "shape": "circle"}, label=True)]
    snaps = [ClassifierSnapshot("b0", 0, "A", clf.frozen_copy(), window)]
    req, _ = build_selection_request(window, snaps, ["size", "color", "shape"], [False, True], shuffle_seed=3)

    selector = LLMSelector(client=AlwaysPythonClient(), name="loop_test", allow_python=True, max_python_execs=4)
    decision = selector.select(req)
    assert len(decision.python_traces) == 4
    assert decision.action == "NEW"


def test_mvp_experiment1_end_to_end_with_mock_and_baselines() -> None:
    stream = build_stagger_stream(sequence=["A", "B", "A", "C", "B"], block_size=600, seed=42)
    mock = MockLLMClient(reuse_error_threshold=0.25)

    selectors = [
        AlwaysNewSelector(),
        BestRecentErrorSelector(novelty_threshold=0.25),
        StatisticalDistanceSelector(novelty_threshold=0.25),
        LLMSelector(client=mock, name="mock_direct", allow_python=False),
        LLMSelector(client=mock, name="mock_python", allow_python=True, max_python_execs=4),
    ]

    logs, summaries = run_experiment1(
        stream=stream,
        selectors=selectors,
        window_size=32,
        eval_horizon=200,
        history_sample_size=32,
    )

    # 4 drift points after block 0 -> 4 decisions per selector = 20 logs
    assert len(logs) == 20
    by_name = {s.selector_name: s for s in summaries}

    assert by_name["baseline_always_new"].recurrence_recoveries == 0
    assert by_name["baseline_always_new"].first_occurrence_reuses == 0

    # Mock LLM direct and python should recover both recurrences (A at block 2, B at block 4)
    assert by_name["mock_direct"].recurrence_recovery_rate == 1.0
    assert by_name["mock_direct"].python_usage_rate == 0.0

    assert by_name["mock_python"].recurrence_recovery_rate == 1.0
    assert by_name["mock_python"].python_usage_rate == 1.0
    assert by_name["mock_python"].total_python_execs == 4
    assert by_name["mock_python"].total_python_failures == 0
