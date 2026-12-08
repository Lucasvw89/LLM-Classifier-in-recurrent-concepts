from __future__ import annotations

from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_drift_selector.eval.multi_seed import run_experiment1_multi_seed
from llm_drift_selector.logging_utils import load_decision_jsonl
from llm_drift_selector.selectors.baselines import AlwaysNewSelector
from llm_drift_selector.selectors.llm_client import MockLLMClient, OpenAICompatibleClient
from llm_drift_selector.selectors.llm_selector import LLMSelector
from llm_drift_selector.selectors.prompts import (
    build_selection_messages,
    get_prompt_fingerprint,
    parse_llm_action,
    strip_reasoning_blocks,
)
from llm_drift_selector.streams.stagger import build_stagger_stream
from llm_drift_selector.types import CandidateView, SelectionRequest, StreamExample


def test_strip_reasoning_blocks_and_parse_qwen3_think_tags() -> None:
    raw = (
        '<think>\nMaybe {"action": "NEW"}? Wait, cand_1a2b has 0 errors.\n</think>\n'
        '```json\n{"action": "REUSE", "candidate_id": "cand_1a2b", "reason": "best match"}\n```'
    )
    cleaned = strip_reasoning_blocks(raw)
    assert "<think>" not in cleaned
    parsed = parse_llm_action(raw, valid_candidate_ids={"cand_1a2b", "cand_9f00"}, allow_python=True)
    assert parsed.action == "REUSE"
    assert parsed.candidate_id == "cand_1a2b"

    fenced_py = '```python\nacc = 0.9\nprint(f"acc: {acc}")\n```'
    parsed_py = parse_llm_action(fenced_py, valid_candidate_ids={"cand_1a2b"}, allow_python=True)
    assert parsed_py.action == "PYTHON"
    assert 'print(f"acc: {acc}")' in (parsed_py.code or "")
    with pytest.raises(ValueError):
        parse_llm_action(fenced_py, valid_candidate_ids={"cand_1a2b"}, allow_python=False)


def test_prompt_fingerprint_differs_by_mode_and_float_decimals() -> None:
    assert get_prompt_fingerprint(False) != get_prompt_fingerprint(True)
    assert get_prompt_fingerprint(True, 4) != get_prompt_fingerprint(True, 2)

    req = SelectionRequest(
        window_examples=[StreamExample(features={"f1": 1.23456}, label="AA")],
        candidates=[
            CandidateView(
                neutral_id="cand_0001",
                history_samples=[StreamExample(features={"f1": 9.87654}, label="CQ")],
                window_predictions=["AA"],
            )
        ],
        feature_names=["f1"],
        class_values=["AA", "CQ"],
    )
    msg_d3 = build_selection_messages(req, allow_python=False, float_decimals=3)[1]["content"]
    msg_d2 = build_selection_messages(req, allow_python=False, float_decimals=2)[1]["content"]
    assert "1.235" in msg_d3 and "9.877" in msg_d3
    assert "1.23" in msg_d2 and "9.88" in msg_d2
    assert "1.235" not in msg_d2


def test_openai_client_retries_transient_errors_and_captures_reported_model() -> None:
    class TransientServerError(Exception):
        status_code = 503

    class RateLimitError(Exception):
        status_code = 429

    class AuthenticationError(Exception):
        status_code = 401

    attempts = {"count": 0}
    sleeps: list[float] = []

    class FakeCompletions:
        def create(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise TransientServerError("backend busy")
            return SimpleNamespace(
                model="qwen3-32b-instruct-fp8",
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"action":"NEW"}'))],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=15),
            )

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = OpenAICompatibleClient(
        model="Qwen/Qwen3-32B",
        max_retries=3,
        retry_backoff_sec=0.5,
        client_override=fake_sdk,
        sleep_fn=sleeps.append,
    )
    resp = client.chat([{"role": "user", "content": "hi"}])
    assert attempts["count"] == 3
    assert sleeps == [0.5, 1.0]
    assert resp.reported_model == "qwen3-32b-instruct-fp8"
    assert resp.prompt_tokens == 120

    # RateLimitError (429) backs off for 15s+ to ride out per-minute TPM/RPM windows.
    rl_attempts = {"count": 0}
    rl_sleeps: list[float] = []

    class FakeRateLimitCompletions:
        def create(self, **kwargs):
            rl_attempts["count"] += 1
            if rl_attempts["count"] < 3:
                raise RateLimitError("tpm limit")
            return SimpleNamespace(
                model="gemini-3.5-flash-lite",
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"action":"NEW"}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    rl_client = OpenAICompatibleClient(
        model="gemini-3.5-flash-lite",
        max_retries=3,
        retry_backoff_sec=0.5,
        client_override=SimpleNamespace(chat=SimpleNamespace(completions=FakeRateLimitCompletions())),
        sleep_fn=rl_sleeps.append,
    )
    rl_client.chat([{"role": "user", "content": "hi"}])
    assert rl_sleeps == [15.0, 30.0]

    # Non-retryable auth errors fail immediately with 0 retries.
    class FailAuthCompletions:
        def create(self, **kwargs):
            raise AuthenticationError("bad key")

    auth_client = OpenAICompatibleClient(
        model="gpt-6-sol",
        max_retries=3,
        client_override=SimpleNamespace(chat=SimpleNamespace(completions=FailAuthCompletions())),
        sleep_fn=sleeps.append,
    )
    with pytest.raises(AuthenticationError):
        auth_client.chat([{"role": "user", "content": "hi"}])


def test_checkpoint_and_resume_skips_completed_decisions(tmp_path: Path) -> None:
    calls = {"count": 0}
    base_mock = MockLLMClient(reuse_error_threshold=0.25)

    class CountingClient:
        def chat(self, messages: list[dict[str, str]]):
            calls["count"] += 1
            return base_mock.chat(messages)

    ckpt_dir = tmp_path / "run_ckpt"
    selectors_1 = [
        AlwaysNewSelector(),
        LLMSelector(client=CountingClient(), name="counting_direct", allow_python=False),
    ]
    res1 = run_experiment1_multi_seed(
        dataset_name="STAGGER",
        split_name="dev",
        seeds=[101, 102],
        stream_builder=lambda s: build_stagger_stream(sequence=["A", "B", "A"], block_size=300, seed=s),
        selectors=selectors_1,
        window_size=32,
        eval_horizon=200,
        checkpoint_dir=ckpt_dir,
    )
    assert calls["count"] == 4  # 2 drifts * 2 seeds
    loaded = load_decision_jsonl(ckpt_dir / "decisions.jsonl")
    assert len(loaded) == len(res1.decision_logs) == 8

    # Resume same checkpoint: 0 new LLM calls should be made!
    calls["count"] = 0
    selectors_2 = [
        AlwaysNewSelector(),
        LLMSelector(client=CountingClient(), name="counting_direct", allow_python=False),
    ]
    res2 = run_experiment1_multi_seed(
        dataset_name="STAGGER",
        split_name="dev",
        seeds=[101, 102],
        stream_builder=lambda s: build_stagger_stream(sequence=["A", "B", "A"], block_size=300, seed=s),
        selectors=selectors_2,
        window_size=32,
        eval_horizon=200,
        checkpoint_dir=ckpt_dir,
    )
    assert calls["count"] == 0
    assert res2.decision_logs == res1.decision_logs


def test_progress_stream_reports_live_and_cached_steps(tmp_path: Path) -> None:
    buf1 = StringIO()
    ckpt_dir = tmp_path / "prog_ckpt"
    selectors = [AlwaysNewSelector()]

    run_experiment1_multi_seed(
        dataset_name="STAGGER",
        split_name="dev",
        seeds=[101],
        stream_builder=lambda s: build_stagger_stream(sequence=["A", "B", "A"], block_size=300, seed=s),
        selectors=selectors,
        window_size=32,
        eval_horizon=200,
        checkpoint_dir=ckpt_dir,
        progress_stream=buf1,
    )
    out1 = buf1.getvalue()
    assert "Seed 1/1 (seed=101, dataset=STAGGER, w=32)" in out1
    assert "[1/2] blk=1/2" in out1
    assert "[2/2] blk=2/2" in out1
    assert "baseline_always_new ... NEW" in out1

    buf2 = StringIO()
    run_experiment1_multi_seed(
        dataset_name="STAGGER",
        split_name="dev",
        seeds=[101],
        stream_builder=lambda s: build_stagger_stream(sequence=["A", "B", "A"], block_size=300, seed=s),
        selectors=selectors,
        window_size=32,
        eval_horizon=200,
        checkpoint_dir=ckpt_dir,
        progress_stream=buf2,
    )
    assert "[cached]" in buf2.getvalue()


def test_openai_client_rate_limiter_enforces_rpm_tpm_and_interval() -> None:
    fake_now = {"t": 100.0}
    sleeps: list[float] = []

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        fake_now["t"] += sec

    class OkCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                model="gemini-3.8-flash",
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"action":"NEW"}'))],
                usage=SimpleNamespace(prompt_tokens=600, completion_tokens=50),
            )

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=OkCompletions()))

    # Test RPM limit = 2 requests per 60s + min_request_interval = 2s
    client_rpm = OpenAICompatibleClient(
        model="gemini-3.8-flash",
        rpm_limit=2,
        min_request_interval_sec=2.0,
        client_override=sdk,
        sleep_fn=fake_sleep,
        clock_fn=lambda: fake_now["t"],
    )
    client_rpm.chat([{"role": "user", "content": "hi"}])  # t=100.0
    client_rpm.chat([{"role": "user", "content": "hi"}])  # waits 2s -> t=102.0
    client_rpm.chat([{"role": "user", "content": "hi"}])  # RPM full -> waits until t=160.0 (58s)
    assert sleeps == [2.0, 58.0]

    # Test TPM limit = 1000 tokens per 60s
    fake_now["t"] = 200.0
    sleeps.clear()
    client_tpm = OpenAICompatibleClient(
        model="gemini-3.8-flash",
        tpm_limit=1000,
        client_override=sdk,
        sleep_fn=fake_sleep,
        clock_fn=lambda: fake_now["t"],
    )
    client_tpm.chat([{"role": "user", "content": "x" * 300}])  # records 650 tokens at t=200.0
    # Next request estimates 400 tokens (1200 chars // 3); 650+400 > 1000 -> sleeps 60.0s
    client_tpm.chat([{"role": "user", "content": "x" * 1200}])
    assert sleeps == [60.0]


def test_openai_reasoning_model_params_and_400_adaptation() -> None:
    seen_kwargs: list[dict] = []

    class FakeCompletions:
        def create(self, **kwargs):
            seen_kwargs.append(dict(kwargs))
            return SimpleNamespace(
                model="gpt-6-sol",
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"action":"NEW"}'))],
                usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10),
            )

    client = OpenAICompatibleClient(
        model="gpt-6-sol",
        max_tokens=4096,
        reasoning_effort="low",
        client_override=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
    )
    client.chat([{"role": "user", "content": "hi"}])
    assert seen_kwargs[0]["max_completion_tokens"] == 4096
    assert "max_tokens" not in seen_kwargs[0]
    assert "temperature" not in seen_kwargs[0]
    assert seen_kwargs[0]["reasoning_effort"] == "low"

    # Also test auto-adaptation on 400 BadRequestError for custom endpoints
    class BadRequestError(Exception):
        status_code = 400

    calls = []

    class StrictCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if "max_tokens" in kwargs or "temperature" in kwargs:
                raise BadRequestError("Unsupported parameter: 'max_tokens' use 'max_completion_tokens'; 'temperature' unsupported")
            return SimpleNamespace(
                model="custom-reasoner",
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"action":"NEW"}'))],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
            )

    adapt_client = OpenAICompatibleClient(
        model="custom-reasoner",
        base_url="https://custom.example/v1",
        max_tokens=2048,
        client_override=SimpleNamespace(chat=SimpleNamespace(completions=StrictCompletions())),
    )
    adapt_client.chat([{"role": "user", "content": "hi"}])
    assert len(calls) == 2
    assert calls[1]["max_completion_tokens"] == 2048
    assert "temperature" not in calls[1]
