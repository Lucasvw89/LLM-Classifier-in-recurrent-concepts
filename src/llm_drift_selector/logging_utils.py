from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm_drift_selector.eval.experiment1 import DecisionLogRecord, SelectorSummary
    from llm_drift_selector.eval.experiment2 import (
        Exp2MultiSeedSummary,
        Exp2PairedRow,
        Exp2Result,
    )
    from llm_drift_selector.eval.multi_seed import MultiSeedResult, MultiSeedSummary
    from llm_drift_selector.eval.paired import PairedDifferenceRow


def _write_csv(path: Path, items: list[Any]) -> None:
    if not items:
        return
    fieldnames = list(asdict(items[0]).keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow(asdict(item))


def append_decision_jsonl(decisions_path: Path, record: DecisionLogRecord) -> None:
    """Append and flush a single decision record for crash-safe incremental checkpointing."""
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    with decisions_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")
        f.flush()


def load_decision_jsonl(decisions_path: Path) -> list[DecisionLogRecord]:
    """Load persisted decision records from a JSONL checkpoint file."""
    from llm_drift_selector.eval.experiment1 import DecisionLogRecord

    if not decisions_path.exists():
        return []
    records: list[DecisionLogRecord] = []
    with decisions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            raw.setdefault("model_version", "")
            records.append(DecisionLogRecord(**raw))
    return records


def save_run_artifacts(
    output_dir: Path,
    config: dict[str, Any],
    decision_logs: list[DecisionLogRecord],
    summaries: list[SelectorSummary],
) -> Path:
    """Persist run configuration, per-decision JSONL audit logs, and CSV summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **config}
    (output_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    with (output_dir / "decisions.jsonl").open("w", encoding="utf-8") as f:
        for rec in decision_logs:
            f.write(json.dumps(asdict(rec)) + "\n")

    _write_csv(output_dir / "summary.csv", summaries)
    (output_dir / "summary.json").write_text(
        json.dumps([asdict(s) for s in summaries], indent=2),
        encoding="utf-8",
    )
    return output_dir


def save_multi_seed_artifacts(
    output_dir: Path,
    config: dict[str, Any],
    result: MultiSeedResult,
) -> Path:
    """Persist multi-seed decision logs, per-seed summaries, aggregated stats, and paired diffs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **config}
    (output_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    with (output_dir / "decisions.jsonl").open("w", encoding="utf-8") as f:
        for rec in result.decision_logs:
            f.write(json.dumps(asdict(rec)) + "\n")

    _write_csv(output_dir / "per_seed_summary.csv", result.per_seed_rows)
    _write_csv(output_dir / "aggregated_summary.csv", result.aggregated)
    (output_dir / "aggregated_summary.json").write_text(
        json.dumps([asdict(a) for a in result.aggregated], indent=2),
        encoding="utf-8",
    )
    if result.paired_differences:
        _write_csv(output_dir / "paired_differences.csv", result.paired_differences)
        (output_dir / "paired_differences.json").write_text(
            json.dumps([asdict(p) for p in result.paired_differences], indent=2),
            encoding="utf-8",
        )
    return output_dir


def format_summary_table(summaries: list[SelectorSummary]) -> str:
    """Render a compact terminal summary table for a single run."""
    header = (
        f"{'Selector':<32} {'Recov':>12} {'FalseReuse':>10} "
        f"{'Err@200':>9} {'PyRate':>7} {'Lat(ms)':>9} {'Tokens':>9}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for s in summaries:
        recov_str = f"{s.recurrence_recoveries}/{s.num_recurrences} ({s.recurrence_recovery_rate:.0%})"
        false_str = f"{s.first_occurrence_reuses}/{s.num_first_occurrences}"
        tokens = s.total_prompt_tokens + s.total_completion_tokens
        lines.append(
            f"{s.selector_name:<32} {recov_str:>12} {false_str:>10} "
            f"{s.mean_errors_next_200:>9.2f} {s.python_usage_rate:>7.0%} "
            f"{s.mean_latency_ms:>9.1f} {tokens:>9}"
        )
    return "\n".join(lines)


def format_multi_seed_table(aggregated: list[MultiSeedSummary]) -> str:
    """Render a compact terminal summary table across multiple seeds."""
    header = (
        f"{'Selector':<32} {'Recov (mean±std)':>18} {'FalseReuse':>11} "
        f"{'Err@200 (mean±std)':>19} {'PyRate':>7} {'Tok/dec':>9} {'Lat(ms)':>9}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for a in aggregated:
        recov_str = f"{a.mean_recovery_rate:.1%} ± {a.std_recovery_rate:.1%}"
        err_str = f"{a.mean_errors_next_200:.2f} ± {a.std_errors_next_200:.2f}"
        false_str = f"{a.mean_first_occurrence_reuses:.2f} ({a.total_first_occurrence_reuses})"
        lines.append(
            f"{a.selector_name:<32} {recov_str:>18} {false_str:>11} "
            f"{err_str:>19} {a.mean_python_usage_rate:>7.0%} "
            f"{a.mean_tokens_per_decision:>9.0f} {a.mean_latency_ms:>9.1f}"
        )
    return "\n".join(lines)


def format_paired_table(paired_rows: list[PairedDifferenceRow]) -> str:
    """Render paired per-seed differences (A - B) with mean and std."""
    if not paired_rows:
        return ""
    header = (
        f"{'Comparison (A - B)':<54} {'N':>3} {'ΔRecov':>15} "
        f"{'ΔFalse':>13} {'ΔErr@200':>16} {'ΔTok/dec':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for p in paired_rows:
        label = f"{p.selector_a} - {p.selector_b}"
        if len(label) > 54:
            label = label[:51] + "..."
        d_rec = f"{p.mean_diff_recovery_rate:+.1%}±{p.std_diff_recovery_rate:.1%}"
        d_fls = f"{p.mean_diff_first_occurrence_reuses:+.2f}±{p.std_diff_first_occurrence_reuses:.2f}"
        d_err = f"{p.mean_diff_errors_next_200:+.2f}±{p.std_diff_errors_next_200:.2f}"
        d_tok = f"{p.mean_diff_tokens_per_decision:+.0f}"
        lines.append(
            f"{label:<54} {p.num_paired_seeds:>3} {d_rec:>15} "
            f"{d_fls:>13} {d_err:>16} {d_tok:>10}"
        )
    return "\n".join(lines)


def save_exp2_artifacts(
    output_dir: Path,
    config: dict[str, Any],
    result: Exp2Result,
) -> Path:
    """Persist Experiment 2 logs, per-seed summaries, aggregated stats, and paired diffs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **config}
    (output_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    with (output_dir / "exp2_decisions.jsonl").open("w", encoding="utf-8") as f:
        for rec in result.decision_logs:
            f.write(json.dumps(asdict(rec)) + "\n")

    _write_csv(output_dir / "exp2_per_seed_summary.csv", result.per_seed_rows)
    _write_csv(output_dir / "exp2_aggregated_summary.csv", result.aggregated)
    (output_dir / "exp2_aggregated_summary.json").write_text(
        json.dumps([asdict(a) for a in result.aggregated], indent=2),
        encoding="utf-8",
    )
    if result.paired_differences:
        _write_csv(output_dir / "exp2_paired_differences.csv", result.paired_differences)
        (output_dir / "exp2_paired_differences.json").write_text(
            json.dumps([asdict(p) for p in result.paired_differences], indent=2),
            encoding="utf-8",
        )
    return output_dir


def format_exp2_table(aggregated: list[Exp2MultiSeedSummary]) -> str:
    """Render compact Experiment 2 summary table."""
    header = (
        f"{'System':<32} {'PreqAcc (mean±std)':>19} {'Err@200Post':>16} "
        f"{'Delay':>12} {'DetRate':>8} {'FA':>6} {'PyRate':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for a in aggregated:
        acc_s = f"{a.mean_prequential_accuracy:.2%} ± {a.std_prequential_accuracy:.2%}"
        err_s = f"{a.mean_errors_200_post_real_drift:.2f} ± {a.std_errors_200_post_real_drift:.2f}"
        delay_s = (
            f"{a.mean_detection_delay:.1f}±{a.std_detection_delay:.1f}"
            if a.mean_detection_delay is not None
            else "n/a"
        )
        lines.append(
            f"{a.selector_name:<32} {acc_s:>19} {err_s:>16} "
            f"{delay_s:>12} {a.mean_detected_drift_rate:>8.0%} "
            f"{a.mean_false_alarms:>6.1f} {a.mean_python_usage_rate:>7.0%}"
        )
    return "\n".join(lines)


def format_exp2_paired_table(paired_rows: list[Exp2PairedRow]) -> str:
    """Render Experiment 2 paired per-seed differences (A - B)."""
    if not paired_rows:
        return ""
    header = (
        f"{'Comparison (A - B)':<54} {'N':>3} {'ΔPreqAcc':>16} "
        f"{'ΔErr@200Post':>16} {'ΔDelay':>13}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for p in paired_rows:
        label = f"{p.selector_a} - {p.selector_b}"
        if len(label) > 54:
            label = label[:51] + "..."
        d_acc = f"{p.mean_diff_prequential_accuracy:+.2%}±{p.std_diff_prequential_accuracy:.2%}"
        d_err = f"{p.mean_diff_errors_200_post_real_drift:+.2f}±{p.std_diff_errors_200_post_real_drift:.2f}"
        d_del = (
            f"{p.mean_diff_detection_delay:+.1f}±{p.std_diff_detection_delay:.1f}"
            if p.mean_diff_detection_delay is not None
            else "n/a"
        )
        lines.append(f"{label:<54} {p.num_paired_seeds:>3} {d_acc:>16} {d_err:>16} {d_del:>13}")
    return "\n".join(lines)
