from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from llm_drift_selector.types import SelectionRequest, StreamExample


GENERAL_SELECTION_INSTRUCTION = """\
You are selecting a classifier after a concept change in a data stream.
You are given:
1. A small labeled window of examples from the current concept.
2. Predictions made by previously saved candidate classifiers (identified by neutral IDs) on this window.
3. Historical labeled samples collected when each candidate classifier was saved.

Your task is to decide whether the current concept matches one of the saved candidates \
(and should REUSE that candidate), or represents a NEW concept where training a fresh \
classifier is better.

Respond ONLY with a single valid JSON object (no extra prose outside JSON)."""

DIRECT_RESPONSE_FORMAT = """\
Response schema:
- To reuse a candidate: {"action": "REUSE", "candidate_id": "<neutral_id>", "reason": "<short explanation>"}
- To train a new classifier: {"action": "NEW", "reason": "<short explanation>"}"""

PYTHON_RESPONSE_FORMAT = """\
You may answer immediately OR write Python code to inspect the exact data in memory before deciding \
(up to {max_execs} Python executions total).
Available in Python globals (read-only copies):
- `window_df`: pandas DataFrame with columns {feature_cols} + ['label']
- `preds_df`: pandas DataFrame with column 'label' and one column per candidate ID
- `history_dfs`: dict mapping each candidate ID to its historical pandas DataFrame
- Pre-imported modules: `np` (numpy), `pd` (pandas), `scipy`, `stats` (scipy.stats)

Response schema:
- To run Python analysis: {"action": "PYTHON", "code": "<python script printing insights to stdout>", "reason": "<what you are checking>"}
- To reuse a candidate: {"action": "REUSE", "candidate_id": "<neutral_id>", "reason": "<short explanation>"}
- To train a new classifier: {"action": "NEW", "reason": "<short explanation>"}"""


def get_prompt_fingerprint(allow_python: bool, max_python_execs: int = 4) -> str:
    """Return a short SHA-256 fingerprint of the frozen selection instruction template."""
    fmt = (
        PYTHON_RESPONSE_FORMAT.replace("{max_execs}", str(max_python_execs))
        if allow_python
        else DIRECT_RESPONSE_FORMAT
    )
    canonical = f"{GENERAL_SELECTION_INSTRUCTION}\n\n{fmt}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _format_value(val: Any, float_decimals: int = 3) -> str:
    if isinstance(val, float):
        return f"{val:.{float_decimals}f}"
    return str(val)


def _examples_to_csv(
    examples: list[StreamExample],
    feature_names: list[str],
    float_decimals: int = 3,
) -> str:
    header = ",".join([*feature_names, "label"])
    lines = [header]
    for ex in examples:
        row = [_format_value(ex.features.get(f), float_decimals) for f in feature_names]
        row.append(_format_value(ex.label, float_decimals))
        lines.append(",".join(row))
    return "\n".join(lines)


def _predictions_to_csv(request: SelectionRequest, float_decimals: int = 3) -> str:
    cand_ids = [c.neutral_id for c in request.candidates]
    lines = [",".join(["idx", "label", *cand_ids])]
    for idx, ex in enumerate(request.window_examples):
        preds = [_format_value(c.window_predictions[idx], float_decimals) for c in request.candidates]
        lines.append(",".join([str(idx), _format_value(ex.label, float_decimals), *preds]))
    return "\n".join(lines)


def build_selection_messages(
    request: SelectionRequest,
    allow_python: bool,
    max_python_execs: int = 4,
    float_decimals: int = 3,
) -> list[dict[str, str]]:
    """Build identical data prompts for Direct and Optional-Python conditions."""
    if allow_python:
        format_block = (
            PYTHON_RESPONSE_FORMAT
            .replace("{max_execs}", str(max_python_execs))
            .replace("{feature_cols}", str(request.feature_names))
        )
    else:
        format_block = DIRECT_RESPONSE_FORMAT

    system_msg = f"{GENERAL_SELECTION_INSTRUCTION}\n\n{format_block}"

    cand_ids = [c.neutral_id for c in request.candidates]
    sections = [
        f"Candidate IDs: {', '.join(cand_ids)}",
        "### Current Window (labeled)\n"
        + _examples_to_csv(request.window_examples, request.feature_names, float_decimals),
        "### Candidate Predictions on Current Window\n"
        + _predictions_to_csv(request, float_decimals),
    ]
    for cand in request.candidates:
        sections.append(
            f"### Historical Sample for {cand.neutral_id}\n"
            + _examples_to_csv(cand.history_samples, request.feature_names, float_decimals)
        )

    user_msg = "\n\n".join(sections)
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


@dataclass(frozen=True)
class ParsedAction:
    action: Literal["REUSE", "NEW", "PYTHON"]
    candidate_id: str | None = None
    code: str | None = None
    reason: str = ""


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def strip_reasoning_blocks(raw_text: str) -> str:
    """Remove `<think>...</think>` blocks emitted by reasoning models like Qwen3."""
    return _THINK_BLOCK_RE.sub("", raw_text).strip()


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = strip_reasoning_blocks(raw_text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        obj = json.loads(fence_match.group(1))
        if isinstance(obj, dict):
            return obj

    # Last-resort balanced brace extraction
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj

    raise ValueError("No valid JSON object found in LLM response")


def parse_llm_action(
    raw_text: str,
    valid_candidate_ids: set[str],
    allow_python: bool,
) -> ParsedAction:
    """Parse and validate a structured action returned by an LLM."""
    cleaned = strip_reasoning_blocks(raw_text)
    try:
        payload = _extract_json_object(cleaned)
    except ValueError:
        if allow_python:
            py_match = _PYTHON_FENCE_RE.search(cleaned)
            if py_match and py_match.group(1).strip():
                return ParsedAction(
                    action="PYTHON",
                    code=py_match.group(1).strip(),
                    reason="Extracted fenced Python code block.",
                )
        raise

    action_raw = str(payload.get("action", "")).strip().upper()
    reason = str(payload.get("reason", ""))

    if action_raw == "NEW":
        return ParsedAction(action="NEW", reason=reason)

    if action_raw == "REUSE":
        cid = str(payload.get("candidate_id", "")).strip()
        if cid not in valid_candidate_ids:
            raise ValueError(f"Invalid candidate_id '{cid}'. Valid: {sorted(valid_candidate_ids)}")
        return ParsedAction(action="REUSE", candidate_id=cid, reason=reason)

    if action_raw == "PYTHON":
        if not allow_python:
            raise ValueError("PYTHON action is not allowed in direct mode")
        code = payload.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("PYTHON action requires non-empty string 'code'")
        return ParsedAction(action="PYTHON", code=code, reason=reason)

    raise ValueError(f"Unsupported action '{action_raw}'")
