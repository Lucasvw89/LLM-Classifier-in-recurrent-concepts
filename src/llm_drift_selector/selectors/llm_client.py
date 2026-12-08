from __future__ import annotations

import json
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Protocol, TextIO


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by an LLM backend."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    reported_model: str = ""


class LLMClient(Protocol):
    """Protocol for chat-based LLM backends (mock, local OpenAI-compatible, or remote API)."""

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        ...


def _is_rate_limit_error(exc: Exception) -> bool:
    return type(exc).__name__ == "RateLimitError" or getattr(exc, "status_code", None) == 429


def _retry_delay_seconds(exc: Exception, attempt: int, base_backoff: float) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after is not None:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
    if _is_rate_limit_error(exc):
        # TPM/RPM buckets typically reset over tens of seconds rather than 1-2s.
        return max(15.0 * (attempt + 1), base_backoff * (2**attempt))
    return base_backoff * (2**attempt)


def _is_retryable_error(exc: Exception) -> bool:
    name = type(exc).__name__
    if name in {"AuthenticationError", "PermissionDeniedError", "BadRequestError", "NotFoundError"}:
        return False
    if name in {
        "RateLimitError",
        "APITimeoutError",
        "APIConnectionError",
        "InternalServerError",
        "TimeoutError",
        "ConnectionError",
    }:
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and (status_code == 429 or status_code >= 500)


class OpenAICompatibleClient:
    """Client for OpenAI APIs and local OpenAI-compatible servers (vLLM, SGLang, Ollama)."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int = 1024,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
        rpm_limit: float | None = None,
        tpm_limit: int | None = None,
        min_request_interval_sec: float = 0.0,
        reasoning_effort: str | None = None,
        use_max_completion_tokens: bool | None = None,
        client_override: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        status_stream: TextIO | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max(0, max_retries)
        self.retry_backoff_sec = retry_backoff_sec
        self.rpm_limit = rpm_limit if (rpm_limit is not None and rpm_limit > 0) else None
        self.tpm_limit = tpm_limit if (tpm_limit is not None and tpm_limit > 0) else None
        self.min_request_interval_sec = max(0.0, min_request_interval_sec)
        self.reasoning_effort = reasoning_effort

        is_openai_host = base_url is None or "api.openai.com" in base_url
        m_low = model.lower()
        is_reasoning_model = is_openai_host and any(
            m_low.startswith(prefix) for prefix in ("gpt-6", "gpt-5", "o1", "o3", "o4", "o5")
        )
        self._use_max_completion_tokens = (
            use_max_completion_tokens
            if use_max_completion_tokens is not None
            else is_reasoning_model
        )
        self._omit_temperature = (
            temperature is None
            or (reasoning_effort is not None and reasoning_effort != "none")
            or (is_reasoning_model and reasoning_effort != "none")
        )

        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._status_stream = status_stream
        self._req_timestamps: deque[float] = deque()
        self._token_usage_window: deque[tuple[float, int]] = deque()
        self._last_req_ts: float | None = None

        if client_override is not None:
            self._client = client_override
        else:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=timeout_sec,
            )

    def _prune_windows(self, now: float) -> None:
        cutoff = now - 60.0
        while self._req_timestamps and self._req_timestamps[0] <= cutoff:
            self._req_timestamps.popleft()
        while self._token_usage_window and self._token_usage_window[0][0] <= cutoff:
            self._token_usage_window.popleft()

    @staticmethod
    def _estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
        chars = sum(len(m.get("content", "")) for m in messages)
        return max(1, chars // 3)

    def _wait_for_rate_limits(self, estimated_tokens: int) -> None:
        while True:
            now = self._clock_fn()
            self._prune_windows(now)
            wait_sec = 0.0
            reasons: list[str] = []

            if self.min_request_interval_sec > 0 and self._last_req_ts is not None:
                gap = (self._last_req_ts + self.min_request_interval_sec) - now
                if gap > wait_sec:
                    wait_sec = gap
                    reasons.append(f"interval {self.min_request_interval_sec:.1f}s")

            if self.rpm_limit is not None:
                # Enforce at most `rpm_limit` requests in any 60s sliding window.
                max_reqs = max(1, int(self.rpm_limit))
                if len(self._req_timestamps) >= max_reqs:
                    rpm_wait = (self._req_timestamps[0] + 60.0) - now
                    if rpm_wait > wait_sec:
                        wait_sec = rpm_wait
                        reasons.append(f"RPM {len(self._req_timestamps)}/{self.rpm_limit:g}")

            if self.tpm_limit is not None and self._token_usage_window:
                used_tokens = sum(tok for _, tok in self._token_usage_window)
                if used_tokens + estimated_tokens > self.tpm_limit:
                    # Find earliest timestamp expiration that drops usage low enough.
                    needed_to_free = (used_tokens + estimated_tokens) - self.tpm_limit
                    freed = 0
                    target_ts = self._token_usage_window[-1][0]
                    for ts, tok in self._token_usage_window:
                        freed += tok
                        target_ts = ts
                        if freed >= needed_to_free:
                            break
                    tpm_wait = (target_ts + 60.0) - now
                    if tpm_wait > wait_sec:
                        wait_sec = tpm_wait
                        reasons.append(f"TPM {used_tokens}+{estimated_tokens}/{self.tpm_limit}")

            if wait_sec <= 0.0:
                return
            if self._status_stream is not None:
                self._status_stream.write(
                    f"[rate-limit {', '.join(reasons)}: sleeping {wait_sec:.1f}s] "
                )
                self._status_stream.flush()
            self._sleep_fn(wait_sec)

    def _record_usage(self, now: float, tokens: int) -> None:
        self._last_req_ts = now
        self._req_timestamps.append(now)
        if tokens > 0:
            self._token_usage_window.append((now, tokens))

    def _build_create_kwargs(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self._use_max_completion_tokens:
            kwargs["max_completion_tokens"] = self.max_tokens
        else:
            kwargs["max_tokens"] = self.max_tokens
        if not self._omit_temperature and self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs

    def _adapt_bad_request_params(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        adapted = False
        if "max_tokens" in msg and "max_completion_tokens" in msg and not self._use_max_completion_tokens:
            self._use_max_completion_tokens = True
            adapted = True
        if "temperature" in msg and not self._omit_temperature:
            self._omit_temperature = True
            adapted = True
        return adapted

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        est_tokens = self._estimate_prompt_tokens(messages)
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_limits(est_tokens)
            req_ts = self._clock_fn()
            start = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(**self._build_create_kwargs(messages))
                latency_ms = (time.perf_counter() - start) * 1000.0
                text = resp.choices[0].message.content or ""
                usage = resp.usage
                p_tok = int(usage.prompt_tokens) if usage else 0
                c_tok = int(usage.completion_tokens) if usage else 0
                total_tok = (p_tok + c_tok) if (p_tok + c_tok) > 0 else est_tokens
                self._record_usage(req_ts, total_tok)
                reported = getattr(resp, "model", None) or self.model
                return LLMResponse(
                    text=text,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    latency_ms=latency_ms,
                    reported_model=str(reported),
                )
            except Exception as exc:
                self._record_usage(req_ts, 0)
                last_exc = exc
                if type(exc).__name__ == "BadRequestError" or getattr(exc, "status_code", None) == 400:
                    if attempt < self.max_retries and self._adapt_bad_request_params(exc):
                        continue
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                delay = _retry_delay_seconds(exc, attempt, self.retry_backoff_sec)
                if delay > 0:
                    if self._status_stream is not None:
                        self._status_stream.write(
                            f"[retry {attempt + 1}/{self.max_retries} after {type(exc).__name__}: sleeping {delay:.1f}s] "
                        )
                        self._status_stream.flush()
                    self._sleep_fn(delay)

        assert last_exc is not None
        raise last_exc


_PREDS_SECTION_RE = re.compile(
    r"### Candidate Predictions on Current Window\n(.*?)(?:\n\n### |\Z)",
    re.DOTALL,
)


def _compute_errors_from_prompt(user_prompt: str) -> dict[str, float]:
    match = _PREDS_SECTION_RE.search(user_prompt)
    if not match:
        return {}
    lines = [ln.strip() for ln in match.group(1).strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return {}
    header = lines[0].split(",")
    cand_ids = header[2:]
    errors = {cid: 0 for cid in cand_ids}
    total = len(lines) - 1
    for line in lines[1:]:
        parts = line.split(",")
        label = parts[1]
        for cid, pred in zip(cand_ids, parts[2:]):
            if pred != label:
                errors[cid] += 1
    return {cid: cnt / total for cid, cnt in errors.items()}


class MockLLMClient:
    """Deterministic offline LLM mock for smoke testing both Direct and Python-optional loops."""

    def __init__(self, reuse_error_threshold: float = 0.25) -> None:
        self.reuse_error_threshold = reuse_error_threshold

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        system_prompt = messages[0]["content"]
        user_prompt = messages[1]["content"]
        allow_python = '"action": "PYTHON"' in system_prompt
        python_disabled_for_final = any(
            "Do NOT emit PYTHON" in m["content"] for m in messages[2:]
        )
        has_python_result = any(
            m["role"] == "user" and m["content"].startswith("Python execution #")
            for m in messages[2:]
        )

        # Turn 1 in python_optional mode: emit real Python diagnostic code.
        if allow_python and not has_python_result and not python_disabled_for_final:
            code = (
                "import json\n"
                "cands = [c for c in preds_df.columns if c != 'label']\n"
                "err_rates = {c: float((preds_df[c] != preds_df['label']).mean()) for c in cands}\n"
                "ranked = sorted(err_rates.items(), key=lambda kv: kv[1])\n"
                "disagreements = 0\n"
                "if len(ranked) >= 2:\n"
                "    c1, c2 = ranked[0][0], ranked[1][0]\n"
                "    disagreements = int((preds_df[c1] != preds_df[c2]).sum())\n"
                "print(json.dumps({'error_rates': err_rates, 'top2_disagreements': disagreements}))\n"
            )
            payload: dict[str, Any] = {
                "action": "PYTHON",
                "code": code,
                "reason": "Inspect candidate error rates and top-2 disagreement counts.",
            }
            return LLMResponse(
                text=json.dumps(payload),
                prompt_tokens=max(1, len(user_prompt) // 4),
                completion_tokens=80,
                latency_ms=2.0,
                reported_model="mock-llm",
            )

        # If Python ran, read the JSON printed by our script from the latest tool message.
        err_rates: dict[str, float] = {}
        if has_python_result:
            last_msg = messages[-1]["content"]
            for line in reversed(last_msg.splitlines()):
                line = line.strip()
                if line.startswith("{") and "error_rates" in line:
                    err_rates = json.loads(line)["error_rates"]
                    break
        if not err_rates:
            err_rates = _compute_errors_from_prompt(user_prompt)

        if err_rates:
            best_cid, best_err = min(err_rates.items(), key=lambda kv: kv[1])
            if best_err <= self.reuse_error_threshold:
                decision = {
                    "action": "REUSE",
                    "candidate_id": best_cid,
                    "reason": f"MockLLM selected lowest window error ({best_err:.3f}).",
                }
            else:
                decision = {
                    "action": "NEW",
                    "reason": f"MockLLM detected high error ({best_err:.3f} > {self.reuse_error_threshold:.3f}).",
                }
        else:
            decision = {"action": "NEW", "reason": "No candidates available."}

        return LLMResponse(
            text=json.dumps(decision),
            prompt_tokens=max(1, len(user_prompt) // 4),
            completion_tokens=35,
            latency_ms=1.5,
            reported_model="mock-llm",
        )
