from __future__ import annotations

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


def _format_value(val: Any) -> str:
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def _examples_to_csv(examples: list[StreamExample], feature_names: list[str]) -> str:
    header = ",".join([*feature_names, "label"])
    lines = [header]
    for ex in examples:
        row = [_format_value(ex.features.get(f)) for f in feature_names]
        row.append(_format_value(ex.label))
        lines.append(",".join(row))
    return "\n".join(lines)


def _predictions_to_csv(request: SelectionRequest) -> str:
    cand_ids = [c.neutral_id for c in request.candidates]
    lines = [",".join(["idx", "label", *cand_ids])]
    for idx, ex in enumerate(request.window_examples):
        preds = [_format_value(c.window_predictions[idx]) for c in request.candidates]
        lines.append(",".join([str(idx), _format_value(ex.label), *preds]))
    return "\n".join(lines)


def build_selection_messages(
    request: SelectionRequest,
    allow_python: bool,
    max_python_execs: int = 4,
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
        + _examples_to_csv(request.window_examples, request.feature_names),
        "### Candidate Predictions on Current Window\n"
        + _predictions_to_csv(request),
    ]
    for cand in request.candidates:
        sections.append(
            f"### Historical Sample for {cand.neutral_id}\n"
            + _examples_to_csv(cand.history_samples, request.feature_names)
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


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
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
    payload = _extract_json_object(raw_text)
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
