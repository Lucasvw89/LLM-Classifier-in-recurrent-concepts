from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd

from llm_drift_selector.types import PythonExecutionTrace, SelectionRequest


_SANDBOX_HARNESS = """\
import pickle
import sys
import numpy as np
import pandas as pd
import scipy
from scipy import stats

with open(sys.argv[1], "rb") as f:
    payload = pickle.load(f)

with open(sys.argv[2], "r", encoding="utf-8") as f:
    user_code = f.read()

exec_globals = {
    "__builtins__": __builtins__,
    "np": np,
    "numpy": np,
    "pd": pd,
    "pandas": pd,
    "scipy": scipy,
    "stats": stats,
    "window_df": payload["window_df"].copy(deep=True),
    "preds_df": payload["preds_df"].copy(deep=True),
    "history_dfs": {k: v.copy(deep=True) for k, v in payload["history_dfs"].items()},
}

exec(compile(user_code, "<llm_python>", "exec"), exec_globals)
"""


def _examples_to_dataframe(examples: list[Any], feature_names: list[str]) -> pd.DataFrame:
    rows = []
    for ex in examples:
        row = {fname: ex.features.get(fname) for fname in feature_names}
        row["label"] = ex.label
        rows.append(row)
    return pd.DataFrame(rows)


def build_sandbox_payload(request: SelectionRequest) -> dict[str, Any]:
    """Convert a context-free SelectionRequest into DataFrames for Python analysis."""
    window_df = _examples_to_dataframe(request.window_examples, request.feature_names)

    pred_cols: dict[str, list[Any]] = {
        "label": [ex.label for ex in request.window_examples]
    }
    history_dfs: dict[str, pd.DataFrame] = {}
    for cand in request.candidates:
        pred_cols[cand.neutral_id] = list(cand.window_predictions)
        history_dfs[cand.neutral_id] = _examples_to_dataframe(
            cand.history_samples, request.feature_names
        )

    preds_df = pd.DataFrame(pred_cols)
    return {
        "window_df": window_df,
        "preds_df": preds_df,
        "history_dfs": history_dfs,
    }


def _truncate(text: str, max_chars: int = 4000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"


def run_python_in_sandbox(
    code: str,
    request: SelectionRequest,
    iteration: int,
    timeout_sec: float = 5.0,
    max_output_chars: int = 4000,
) -> PythonExecutionTrace:
    """Execute LLM-generated Python in an isolated subprocess with read-only copies."""
    payload = build_sandbox_payload(request)
    start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="llm_drift_py_") as tmpdir:
        tmp = Path(tmpdir)
        data_path = tmp / "context_data.pkl"
        code_path = tmp / "user_code.py"
        harness_path = tmp / "harness.py"

        with data_path.open("wb") as f:
            pickle.dump(payload, f)
        code_path.write_text(code, encoding="utf-8")
        harness_path.write_text(_SANDBOX_HARNESS, encoding="utf-8")

        # Strip sensitive environment variables (e.g. API keys) from child process.
        safe_env = {
            "PATH": os.environ.get("PATH", ""),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
            "MPLBACKEND": "Agg",
        }

        try:
            proc = subprocess.run(
                [sys.executable, str(harness_path), str(data_path), str(code_path)],
                cwd=tmpdir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return PythonExecutionTrace(
                iteration=iteration,
                code=code,
                stdout=_truncate(proc.stdout, max_output_chars),
                stderr=_truncate(proc.stderr, max_output_chars),
                timed_out=False,
                success=(proc.returncode == 0),
                duration_ms=elapsed_ms,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            timeout_msg = f"TimeoutError: execution exceeded {timeout_sec:.1f}s limit."
            combined_err = f"{stderr}\n{timeout_msg}".strip()
            return PythonExecutionTrace(
                iteration=iteration,
                code=code,
                stdout=_truncate(stdout, max_output_chars),
                stderr=_truncate(combined_err, max_output_chars),
                timed_out=True,
                success=False,
                duration_ms=elapsed_ms,
            )
