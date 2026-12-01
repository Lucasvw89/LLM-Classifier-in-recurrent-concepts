from __future__ import annotations

import time

from llm_drift_selector.sandbox.python_runner import run_python_in_sandbox
from llm_drift_selector.selectors.llm_client import LLMClient
from llm_drift_selector.selectors.prompts import build_selection_messages, parse_llm_action
from llm_drift_selector.types import PythonExecutionTrace, SelectionDecision, SelectionRequest


class LLMSelector:
    """LLM-based classifier selector supporting Direct and Optional-Python modes."""

    def __init__(
        self,
        client: LLMClient,
        name: str,
        allow_python: bool = False,
        max_python_execs: int = 4,
        python_timeout_sec: float = 5.0,
        float_decimals: int = 3,
    ) -> None:
        self.client = client
        self._name = name
        self.allow_python = allow_python
        self.max_python_execs = max_python_execs
        self.python_timeout_sec = python_timeout_sec
        self.float_decimals = float_decimals

    @property
    def name(self) -> str:
        return self._name

    def select(self, request: SelectionRequest) -> SelectionDecision:
        if not request.candidates:
            return SelectionDecision(action="NEW", chosen_neutral_id=None)

        start_total = time.perf_counter()
        messages = build_selection_messages(
            request,
            allow_python=self.allow_python,
            max_python_execs=self.max_python_execs,
            float_decimals=self.float_decimals,
        )
        valid_ids = {c.neutral_id for c in request.candidates}

        total_prompt_tokens = 0
        total_completion_tokens = 0
        traces: list[PythonExecutionTrace] = []
        raw_responses: list[str] = []
        reported_model = ""
        parse_retries = 0
        max_turns = (self.max_python_execs + 2) if self.allow_python else 2

        for _ in range(max_turns):
            resp = self.client.chat(messages)
            total_prompt_tokens += resp.prompt_tokens
            total_completion_tokens += resp.completion_tokens
            if resp.reported_model:
                reported_model = resp.reported_model
            raw_responses.append(resp.text)

            allow_python_now = self.allow_python and (len(traces) < self.max_python_execs)
            try:
                parsed = parse_llm_action(
                    resp.text,
                    valid_candidate_ids=valid_ids,
                    allow_python=allow_python_now,
                )
            except ValueError as exc:
                parse_retries += 1
                messages.append({"role": "assistant", "content": resp.text})
                if parse_retries >= 2:
                    elapsed_ms = (time.perf_counter() - start_total) * 1000.0
                    return SelectionDecision(
                        action="NEW",
                        chosen_neutral_id=None,
                        raw_response="\n---\n".join(raw_responses),
                        latency_ms=elapsed_ms,
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        used_python=bool(traces),
                        python_traces=traces,
                        fallback_used=True,
                        error=f"Parse failure after retry: {exc}",
                        model_version=reported_model,
                    )
                extra = " Do NOT emit PYTHON anymore." if not allow_python_now else ""
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Invalid response format ({exc}).{extra} "
                            "Reply ONLY with valid JSON matching the schema."
                        ),
                    }
                )
                continue

            if parsed.action in ("REUSE", "NEW"):
                elapsed_ms = (time.perf_counter() - start_total) * 1000.0
                return SelectionDecision(
                    action=parsed.action,
                    chosen_neutral_id=parsed.candidate_id,
                    raw_response="\n---\n".join(raw_responses),
                    latency_ms=elapsed_ms,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    used_python=bool(traces),
                    python_traces=traces,
                    fallback_used=False,
                    model_version=reported_model,
                )

            # Handle PYTHON action
            exec_num = len(traces) + 1
            trace = run_python_in_sandbox(
                code=parsed.code or "",
                request=request,
                iteration=exec_num,
                timeout_sec=self.python_timeout_sec,
            )
            traces.append(trace)

            messages.append({"role": "assistant", "content": resp.text})
            remaining = self.max_python_execs - len(traces)
            result_parts = [f"Python execution #{exec_num} (success={trace.success}):"]
            if trace.stdout:
                result_parts.append(f"STDOUT:\n{trace.stdout}")
            if trace.stderr:
                result_parts.append(f"STDERR:\n{trace.stderr}")
            if not trace.stdout and not trace.stderr:
                result_parts.append("(no output printed)")
            if remaining > 0:
                result_parts.append(
                    f"You have {remaining} Python execution(s) remaining. "
                    "Return final JSON (REUSE or NEW), or run another PYTHON check."
                )
            else:
                result_parts.append(
                    f"Python execution limit reached ({self.max_python_execs}/{self.max_python_execs}). "
                    "Do NOT emit PYTHON. You MUST return final JSON (REUSE or NEW) now."
                )
            messages.append({"role": "user", "content": "\n\n".join(result_parts)})

        elapsed_ms = (time.perf_counter() - start_total) * 1000.0
        return SelectionDecision(
            action="NEW",
            chosen_neutral_id=None,
            raw_response="\n---\n".join(raw_responses),
            latency_ms=elapsed_ms,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            used_python=bool(traces),
            python_traces=traces,
            fallback_used=True,
            error="Exceeded maximum conversation turns without final decision.",
            model_version=reported_model,
        )
