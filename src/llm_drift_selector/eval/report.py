from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _tex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def _format_md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_latex_table(caption: str, headers: list[str], rows: list[list[str]]) -> str:
    col_spec = "l" + "r" * (len(headers) - 1)
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_tex_escape(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(_tex_escape(c) for c in row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def _extract_python_snippets(decisions_path: Path, max_snippets: int = 5) -> list[dict[str, Any]]:
    if not decisions_path.exists():
        return []
    snippets: list[dict[str, Any]] = []
    for line in decisions_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        traces = rec.get("python_traces") or []
        if not traces:
            continue
        snippets.append(
            {
                "selector": rec.get("selector_name", ""),
                "seed": rec.get("seed"),
                "block_or_alarm": rec.get("block_index", rec.get("t_alarm")),
                "true_context": rec.get("true_context", rec.get("true_context_at_alarm")),
                "action": rec.get("action"),
                "chosen_context": rec.get("chosen_context"),
                "traces": traces,
            }
        )
        if len(snippets) >= max_snippets:
            break
    return snippets


def export_run_report(
    run_dir: Path | str,
    max_snippets: int = 5,
) -> tuple[Path, Path]:
    """Generate `report.md` and `tables.tex` from an Experiment 1 or Experiment 2 run dir."""
    root = Path(run_dir)
    if not root.exists():
        raise FileNotFoundError(f"Run directory not found: '{root}'")

    md_parts: list[str] = [f"# Experiment Report — `{root.name}`"]
    tex_parts: list[str] = []

    exp1_agg = root / "aggregated_summary.json"
    exp1_paired = root / "paired_differences.json"
    exp2_agg = root / "exp2_aggregated_summary.json"
    exp2_paired = root / "exp2_paired_differences.json"

    if exp1_agg.exists():
        agg_data = json.loads(exp1_agg.read_text(encoding="utf-8"))
        headers = ["Selector", "Recov (mean ± std)", "False Reuse", "Err@200 (mean ± std)", "PyRate", "Tok/dec", "Lat (ms)"]
        rows = []
        for a in agg_data:
            rows.append([
                a["selector_name"],
                f"{a['mean_recovery_rate']:.1%} ± {a['std_recovery_rate']:.1%}",
                f"{a['mean_first_occurrence_reuses']:.2f} ({a['total_first_occurrence_reuses']})",
                f"{a['mean_errors_next_200']:.2f} ± {a['std_errors_next_200']:.2f}",
                f"{a.get('mean_python_usage_rate', 0.0):.0%}",
                f"{a.get('mean_tokens_per_decision', 0.0):.0f}",
                f"{a.get('mean_latency_ms', 0.0):.1f}",
            ])
        md_parts.append("## Experiment 1 — Summary\n\n" + _format_md_table(headers, rows))
        tex_parts.append(_format_latex_table("Experiment 1 Summary", headers, rows))

    if exp1_paired.exists():
        paired_data = json.loads(exp1_paired.read_text(encoding="utf-8"))
        headers = ["Comparison (A - B)", "N", "ΔRecov (mean ± std)", "ΔFalse Reuse", "ΔErr@200 (mean ± std)", "ΔTok/dec"]
        rows = []
        for p in paired_data:
            rows.append([
                f"{p['selector_a']} - {p['selector_b']}",
                str(p["num_paired_seeds"]),
                f"{p['mean_diff_recovery_rate']:+.1%} ± {p['std_diff_recovery_rate']:.1%}",
                f"{p['mean_diff_first_occurrence_reuses']:+.2f} ± {p['std_diff_first_occurrence_reuses']:.2f}",
                f"{p['mean_diff_errors_next_200']:+.2f} ± {p['std_diff_errors_next_200']:.2f}",
                f"{p['mean_diff_tokens_per_decision']:+.0f}",
            ])
        md_parts.append("## Experiment 1 — Paired Differences\n\n" + _format_md_table(headers, rows))
        tex_parts.append(_format_latex_table("Experiment 1 Paired Per-Seed Differences", headers, rows))

    if exp2_agg.exists():
        agg_data = json.loads(exp2_agg.read_text(encoding="utf-8"))
        headers = ["System", "Preq Acc (mean ± std)", "Err@200 Post-Drift", "Delay (mean ± std)", "Det Rate", "False Alarms", "PyRate"]
        rows = []
        for a in agg_data:
            delay_s = (
                f"{a['mean_detection_delay']:.1f} ± {a['std_detection_delay']:.1f}"
                if a.get("mean_detection_delay") is not None
                else "n/a"
            )
            rows.append([
                a["selector_name"],
                f"{a['mean_prequential_accuracy']:.2%} ± {a['std_prequential_accuracy']:.2%}",
                f"{a['mean_errors_200_post_real_drift']:.2f} ± {a['std_errors_200_post_real_drift']:.2f}",
                delay_s,
                f"{a['mean_detected_drift_rate']:.0%}",
                f"{a['mean_false_alarms']:.2f}",
                f"{a['mean_python_usage_rate']:.0%}",
            ])
        md_parts.append("## Experiment 2 — Full Stream Summary\n\n" + _format_md_table(headers, rows))
        tex_parts.append(_format_latex_table("Experiment 2 Full Stream Summary", headers, rows))

    if exp2_paired.exists():
        paired_data = json.loads(exp2_paired.read_text(encoding="utf-8"))
        headers = ["Comparison (A - B)", "N", "ΔPreq Acc", "ΔErr@200 Post-Drift", "ΔDelay"]
        rows = []
        for p in paired_data:
            d_delay = (
                f"{p['mean_diff_detection_delay']:+.1f} ± {p['std_diff_detection_delay']:.1f}"
                if p.get("mean_diff_detection_delay") is not None
                else "n/a"
            )
            rows.append([
                f"{p['selector_a']} - {p['selector_b']}",
                str(p["num_paired_seeds"]),
                f"{p['mean_diff_prequential_accuracy']:+.2%} ± {p['std_diff_prequential_accuracy']:.2%}",
                f"{p['mean_diff_errors_200_post_real_drift']:+.2f} ± {p['std_diff_errors_200_post_real_drift']:.2f}",
                d_delay,
            ])
        md_parts.append("## Experiment 2 — Paired Differences\n\n" + _format_md_table(headers, rows))
        tex_parts.append(_format_latex_table("Experiment 2 Paired Per-Seed Differences", headers, rows))

    snippets = _extract_python_snippets(root / "decisions.jsonl", max_snippets=max_snippets)
    if not snippets:
        snippets = _extract_python_snippets(root / "exp2_decisions.jsonl", max_snippets=max_snippets)
    if snippets:
        snip_lines = ["## Qualitative Python Code Samples"]
        for idx, sn in enumerate(snippets, start=1):
            snip_lines.append(
                f"### Sample {idx}: `{sn['selector']}` (seed={sn['seed']}, step={sn['block_or_alarm']}, "
                f"true={sn['true_context']} -> {sn['action']} {sn['chosen_context']})"
            )
            for tr in sn["traces"]:
                snip_lines.append(f"**Execution #{tr['iteration']} (`success={tr['success']}`):**")
                snip_lines.append(f"```python\n{tr['code'].strip()}\n```")
                if tr.get("stdout"):
                    snip_lines.append(f"Output:\n```text\n{tr['stdout'].strip()[:400]}\n```")
        md_parts.append("\n\n".join(snip_lines))

    report_md = root / "report.md"
    tables_tex = root / "tables.tex"
    report_md.write_text("\n\n".join(md_parts) + "\n", encoding="utf-8")
    tables_tex.write_text("\n\n".join(tex_parts) + "\n", encoding="utf-8")
    return report_md, tables_tex
