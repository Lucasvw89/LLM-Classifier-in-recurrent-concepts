from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from llm_drift_selector.eval.calibrate import (
    DEFAULT_THRESHOLDS_PATH,
    ThresholdCalibrationReport,
    calibrate_dev_thresholds,
    load_calibrated_thresholds,
    save_calibrated_thresholds,
)
from llm_drift_selector.eval.experiment2 import (
    DEFAULT_EXP2_CALIBRATION_PATH,
    calibrate_exp2_adwin,
    load_exp2_calibration,
    make_detector,
    run_experiment2_multi_seed,
    save_exp2_calibration,
)
from llm_drift_selector.eval.multi_seed import (
    MultiSeedResult,
    aggregate_multi_seed_rows,
    build_per_seed_rows_from_logs,
    run_experiment1_multi_seed,
)
from llm_drift_selector.eval.paired import compute_paired_differences, load_logs_from_run_dirs
from llm_drift_selector.eval.report import export_run_report
from llm_drift_selector.logging_utils import (
    format_exp2_paired_table,
    format_exp2_table,
    format_multi_seed_table,
    format_paired_table,
    save_exp2_artifacts,
    save_multi_seed_artifacts,
)
from llm_drift_selector.selectors.base import Selector
from llm_drift_selector.selectors.baselines import (
    AlwaysNewSelector,
    BestRecentErrorSelector,
    StatisticalDistanceSelector,
)
from llm_drift_selector.selectors.llm_client import MockLLMClient, OpenAICompatibleClient
from llm_drift_selector.selectors.llm_selector import LLMSelector
from llm_drift_selector.selectors.prompts import get_prompt_fingerprint
from llm_drift_selector.streams.aqt import DEFAULT_AQT_PATH, build_aqt_stream
from llm_drift_selector.streams.seeds import DEV_SEEDS, TEST_SEEDS
from llm_drift_selector.streams.stagger import DEFAULT_STAGGER_SEQUENCE, build_stagger_stream


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-drift",
        description="Runner for LLM-based classifier selection in recurring concept drift streams.",
    )
    parser.add_argument(
        "--experiment",
        type=int,
        choices=[1, 2],
        default=1,
        help="Experiment protocol: 1 (oracle drifts) or 2 (full stream with drift detector vs SELeCT).",
    )
    parser.add_argument(
        "--detector",
        choices=["adwin", "ztest"],
        default="adwin",
        help="Error-rate drift detector for Experiment 2.",
    )
    parser.add_argument(
        "--adwin-delta",
        type=float,
        default=None,
        help="ADWIN delta for Experiment 2 (defaults to calibrated value in configs/calibrated_exp2.json).",
    )
    parser.add_argument(
        "--exp2-thresholds-file",
        type=str,
        default=str(DEFAULT_EXP2_CALIBRATION_PATH),
        help="Path to calibrated Experiment 2 detector config JSON.",
    )
    parser.add_argument("--ztest-window", type=int, default=100, help="Window size per period for TwoWindowZTestDetector.")
    parser.add_argument("--ztest-alpha", type=float, default=0.01, help="Significance level for TwoWindowZTestDetector.")
    parser.add_argument("--select-python", type=str, default=None, help="Optional Python executable for official BenHals/SELeCT.")
    parser.add_argument("--select-repo", type=str, default=None, help="Optional local path to BenHals/SELeCT repository.")
    parser.add_argument("--no-native-select", action="store_true", help="Skip built-in native Bayesian SELeCT baseline in Exp 2.")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Calibrate baseline novelty thresholds (Exp 1) or ADWIN delta (Exp 2) on DEV_SEEDS.",
    )
    parser.add_argument(
        "--thresholds-file",
        type=str,
        default=str(DEFAULT_THRESHOLDS_PATH),
        help="Path to calibrated thresholds JSON file.",
    )
    parser.add_argument(
        "--no-calibrated-thresholds",
        action="store_true",
        help="Ignore calibrated thresholds file and use default 0.25 thresholds.",
    )
    parser.add_argument(
        "--dataset",
        choices=["stagger", "aqt", "both"],
        default="stagger",
        help="Dataset stream to evaluate.",
    )
    parser.add_argument(
        "--split",
        choices=["single", "dev", "test"],
        default="single",
        help="Seed split: single (--seed), dev (3 dev seeds), or test (5 test seeds).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed used when --split single.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit list of seeds (overrides --split).",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default=None,
        help="Optional fixed context sequence (e.g. A,B,A,C,B or T1,T2,T1). "
        "When omitted, context order varies per seed.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="STAGGER block size (defaults to 1000 for single, 5000 for dev/test).",
    )
    parser.add_argument(
        "--stagger-repeats",
        type=int,
        default=2,
        help="Occurrences per rule in auto-generated STAGGER sequences.",
    )
    parser.add_argument(
        "--aqt-path",
        type=str,
        default=str(DEFAULT_AQT_PATH),
        help="Path to AedesQuinx.csv.",
    )
    parser.add_argument(
        "--aqt-ref-block-size",
        type=int,
        default=4000,
        help="Reference block size for AQT (adjusted to available rows per range).",
    )
    parser.add_argument(
        "--aqt-repeats",
        type=int,
        default=2,
        help="Occurrences per temperature range in AQT (2 => 2000 distinct rows/block).",
    )
    parser.add_argument(
        "--aqt-include-wbf",
        action="store_true",
        help="Include 'wbf' (26 features) instead of the 25 harmonic features (eh_1..eh_25).",
    )
    parser.add_argument(
        "--window-size",
        choices=["32", "128", "both"],
        default="32",
        help="Post-drift labeled window size (32, 128, or both).",
    )
    parser.add_argument("--eval-horizon", type=int, default=200, help="Post-decision evaluation horizon.")
    parser.add_argument("--history-size", type=int, default=32, help="Historical sample size per block.")
    parser.add_argument(
        "--float-decimals",
        type=int,
        choices=[2, 3],
        default=3,
        help="Decimal places for floats formatted in prompts (2 saves ~15-20%% tokens on AQT w=128).",
    )
    parser.add_argument(
        "--llm-backend",
        choices=["mock", "openai", "none"],
        default="mock",
        help="LLM backend to run alongside baselines.",
    )
    parser.add_argument("--model", type=str, default="mock-llm", help="Model name for OpenAI-compatible backend.")
    parser.add_argument("--base-url", type=str, default=None, help="Optional OpenAI-compatible base URL.")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY", help="Env var holding API key.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per turn.")
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high"],
        default=None,
        help="Optional reasoning_effort parameter (for OpenAI reasoning models like gpt-6-sol).",
    )
    parser.add_argument("--llm-timeout", type=float, default=60.0, help="Request timeout (seconds) per LLM turn.")
    parser.add_argument("--llm-retries", type=int, default=5, help="Max retries for transient LLM errors.")
    parser.add_argument("--rpm", type=float, default=None, help="Optional client-side rate limit in requests per minute (RPM).")
    parser.add_argument("--tpm", type=int, default=None, help="Optional client-side rate limit in tokens per minute (TPM).")
    parser.add_argument(
        "--min-request-interval",
        type=float,
        default=0.0,
        help="Optional minimum delay (seconds) between consecutive LLM API requests.",
    )
    parser.add_argument("--max-python-execs", type=int, default=4, help="Maximum Python executions per decision.")
    parser.add_argument("--python-timeout", type=float, default=5.0, help="Timeout (seconds) per sandbox Python execution.")
    parser.add_argument(
        "--resume-dir",
        type=str,
        default=None,
        help="Existing run directory to resume incrementally from its decisions.jsonl checkpoint.",
    )
    parser.add_argument(
        "--analyze-dirs",
        type=str,
        nargs="+",
        default=None,
        help="One or more existing run directories to aggregate and compute paired per-seed differences.",
    )
    parser.add_argument(
        "--export-report",
        type=str,
        default=None,
        help="Generate report.md and tables.tex inside an existing run directory.",
    )
    parser.add_argument("--inference-engine", type=str, default=None, help="Local inference engine metadata (e.g. vllm, ollama).")
    parser.add_argument("--quantization", type=str, default=None, help="Quantization metadata (e.g. Q4_K_M, bf16).")
    parser.add_argument("--num-ctx", type=int, default=None, help="Configured local context window metadata.")
    parser.add_argument("--hardware", type=str, default=None, help="Local hardware metadata (e.g. 1xRTX4090).")
    parser.add_argument("--quiet", action="store_true", help="Suppress live per-decision progress output.")
    parser.add_argument("--output-dir", type=str, default="runs", help="Directory for logs and summaries.")
    return parser


def _build_selectors(
    args: argparse.Namespace,
    err_threshold: float,
    dist_threshold: float,
) -> list[Selector]:
    selectors: list[Selector] = [
        AlwaysNewSelector(),
        BestRecentErrorSelector(novelty_threshold=err_threshold),
        StatisticalDistanceSelector(novelty_threshold=dist_threshold),
    ]

    if args.llm_backend == "mock":
        mock_client = MockLLMClient(reuse_error_threshold=err_threshold)
        selectors.append(
            LLMSelector(
                client=mock_client,
                name="mock_llm_direct",
                allow_python=False,
                float_decimals=args.float_decimals,
            )
        )
        selectors.append(
            LLMSelector(
                client=mock_client,
                name="mock_llm_python",
                allow_python=True,
                max_python_execs=args.max_python_execs,
                python_timeout_sec=args.python_timeout,
                float_decimals=args.float_decimals,
            )
        )
    elif args.llm_backend == "openai":
        raw_key = os.environ.get(args.api_key_env, "").strip()
        is_local = bool(
            args.base_url
            and any(host in args.base_url for host in ("localhost", "127.0.0.1", "0.0.0.0"))
        )
        if not raw_key and not is_local:
            raise SystemExit(
                f"Error: environment variable '{args.api_key_env}' is not set or empty. "
                f"Export it in this terminal first (e.g. export {args.api_key_env}='...')."
            )
        api_key = raw_key or "local-no-key"
        client = OpenAICompatibleClient(
            model=args.model,
            base_url=args.base_url,
            api_key=api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout_sec=args.llm_timeout,
            max_retries=args.llm_retries,
            rpm_limit=args.rpm,
            tpm_limit=args.tpm,
            min_request_interval_sec=args.min_request_interval,
            reasoning_effort=args.reasoning_effort,
            status_stream=None if args.quiet else sys.stderr,
        )
        safe_model = args.model.replace("/", "_")
        selectors.append(
            LLMSelector(
                client=client,
                name=f"{safe_model}_direct",
                allow_python=False,
                float_decimals=args.float_decimals,
            )
        )
        selectors.append(
            LLMSelector(
                client=client,
                name=f"{safe_model}_python",
                allow_python=True,
                max_python_execs=args.max_python_execs,
                python_timeout_sec=args.python_timeout,
                float_decimals=args.float_decimals,
            )
        )
    return selectors


def _resolve_seeds(args: argparse.Namespace) -> tuple[str, list[int]]:
    if args.seeds:
        return "custom", list(args.seeds)
    if args.split == "dev":
        return "dev", list(DEV_SEEDS)
    if args.split == "test":
        return "test", list(TEST_SEEDS)
    return "single", [args.seed]


def _resolve_windows(raw: str) -> list[int]:
    return [32, 128] if raw == "both" else [int(raw)]


def _format_calibration_table(reports: list[ThresholdCalibrationReport]) -> str:
    header = (
        f"{'Dataset':<8} {'Win':>4} {'Baseline':<22} {'Threshold':>10} "
        f"{'F1':>6} {'Recov':>7} {'FalseReuse':>11} {'Err@200':>8}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in reports:
        lines.append(
            f"{r.dataset:<8} {r.window_size:>4} {r.selector_key:<22} {r.threshold:>10.4f} "
            f"{r.f1_score:>6.3f} {r.recovery_rate:>7.1%} {r.false_reuse_rate:>11.1%} {r.mean_errors_next_200:>8.2f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = ["stagger", "aqt"] if args.dataset == "both" else [args.dataset]
    windows = _resolve_windows(args.window_size)

    if args.export_report:
        md_path, tex_path = export_run_report(args.export_report)
        print(f"Exported report: {md_path}")
        print(f"Exported LaTeX tables: {tex_path}")
        return 0

    if args.calibrate:
        dev_seeds = list(args.seeds) if args.seeds else list(DEV_SEEDS)
        if args.experiment == 2:
            best_delta, candidates = calibrate_exp2_adwin(
                dev_seeds=dev_seeds,
                window_size=windows[0],
                aqt_path=args.aqt_path,
            )
            out_file = save_exp2_calibration(
                Path(args.exp2_thresholds_file),
                adwin_delta=best_delta,
                candidates=candidates,
                dev_seeds=dev_seeds,
            )
            print(f"Calibrated Exp 2 ADWIN delta={best_delta} saved to: {out_file}")
            for row in candidates:
                print(
                    f"  delta={row['delta']:<6} acc={row['mean_prequential_accuracy']:.3f} "
                    f"err200={row['mean_errors_200_post_real_drift']:.2f} "
                    f"det_rate={row['mean_detected_drift_rate']:.1%} fa={row['mean_false_alarms']:.2f}"
                )
            return 0

        stagger_bs = args.block_size or 5000
        thresholds_map, reports = calibrate_dev_thresholds(
            datasets=[ds.upper() for ds in datasets],
            window_sizes=windows,
            dev_seeds=dev_seeds,
            stagger_block_size=stagger_bs,
            aqt_path=args.aqt_path,
            aqt_repeats=args.aqt_repeats,
            aqt_ref_block_size=args.aqt_ref_block_size,
            aqt_include_wbf=args.aqt_include_wbf,
            eval_horizon=args.eval_horizon,
            history_sample_size=args.history_size,
        )
        out_file = save_calibrated_thresholds(
            Path(args.thresholds_file),
            thresholds_map=thresholds_map,
            reports=reports,
            dev_seeds=dev_seeds,
        )
        print(f"Calibrated thresholds saved to: {out_file} (dev_seeds={dev_seeds})")
        print(_format_calibration_table(reports))
        return 0

    if args.analyze_dirs:
        logs = load_logs_from_run_dirs(args.analyze_dirs)
        per_seed = build_per_seed_rows_from_logs(logs, split_name="merged")
        aggregated = aggregate_multi_seed_rows(per_seed, decision_logs=logs)
        paired = compute_paired_differences(per_seed)
        analysis_dir = Path(args.output_dir) / f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        save_multi_seed_artifacts(
            output_dir=analysis_dir,
            config={"analyzed_dirs": args.analyze_dirs},
            result=MultiSeedResult(
                decision_logs=logs,
                per_seed_rows=per_seed,
                aggregated=aggregated,
                paired_differences=paired,
            ),
        )
        export_run_report(analysis_dir)
        print(f"Analysis saved to: {analysis_dir}")
        print(format_multi_seed_table(aggregated))
        if paired:
            print("\nPaired per-seed differences (A - B):")
            print(format_paired_table(paired))
        return 0

    split_name, seeds = _resolve_seeds(args)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    calibrated = (
        {}
        if args.no_calibrated_thresholds
        else load_calibrated_thresholds(args.thresholds_file)
    )

    if args.resume_dir and (len(datasets) > 1 or len(windows) > 1):
        raise ValueError("--resume-dir targets one run directory; specify a single --dataset and --window-size.")

    parsed_seq = (
        [item.strip() for item in args.sequence.split(",") if item.strip()]
        if args.sequence
        else None
    )

    prompt_hashes = {
        "direct": get_prompt_fingerprint(allow_python=False, max_python_execs=args.max_python_execs),
        "python_optional": get_prompt_fingerprint(allow_python=True, max_python_execs=args.max_python_execs),
    }

    local_inference = {
        k: v
        for k, v in {
            "engine": args.inference_engine,
            "quantization": args.quantization,
            "num_ctx": args.num_ctx,
            "hardware": args.hardware,
        }.items()
        if v is not None
    }

    for ds in datasets:
        if ds == "stagger":
            stagger_block_size = args.block_size or (5000 if split_name in ("dev", "test") else 1000)
            stagger_seq = (
                [s.upper() for s in parsed_seq]
                if parsed_seq is not None
                else (list(DEFAULT_STAGGER_SEQUENCE) if split_name == "single" else None)
            )
            builder = lambda seed, _seq=stagger_seq, _bs=stagger_block_size: build_stagger_stream(
                sequence=_seq,
                block_size=_bs,
                seed=seed,
                repeats_per_context=args.stagger_repeats,
            )
            ds_label = "STAGGER"
        else:
            aqt_seq = [s.upper() for s in parsed_seq] if parsed_seq is not None else None
            builder = lambda seed, _seq=aqt_seq: build_aqt_stream(
                seed=seed,
                csv_path=args.aqt_path,
                sequence=_seq,
                repeats_per_context=args.aqt_repeats,
                reference_block_size=args.aqt_ref_block_size,
                include_wbf=args.aqt_include_wbf,
            )
            ds_label = "AQT"

        for win_size in windows:
            ds_thresholds = calibrated.get(ds_label, {}).get(str(win_size), {})
            err_tau = float(ds_thresholds.get("best_recent_error", 0.25))
            dist_tau = float(ds_thresholds.get("statistical_distance", 0.25))
            selectors = _build_selectors(args, err_threshold=err_tau, dist_threshold=dist_tau)

            if args.experiment == 2:
                adwin_delta = (
                    args.adwin_delta
                    if args.adwin_delta is not None
                    else load_exp2_calibration(args.exp2_thresholds_file)
                )
                out_path = (
                    Path(args.resume_dir)
                    if args.resume_dir
                    else Path(args.output_dir) / f"exp2_{ds}_{split_name}_w{win_size}_{args.llm_backend}_{run_id}"
                )
                det_factory = lambda _dt=args.detector, _d=adwin_delta: make_detector(
                    detector_type=_dt,
                    adwin_delta=_d,
                    ztest_window=args.ztest_window,
                    ztest_alpha=args.ztest_alpha,
                )
                exp2_res = run_experiment2_multi_seed(
                    seeds=seeds,
                    stream_builder=builder,
                    selectors=selectors,
                    split_name=split_name,
                    window_size=win_size,
                    eval_horizon=args.eval_horizon,
                    history_sample_size=args.history_size,
                    detector_factory=det_factory,
                    include_native_select=not args.no_native_select,
                    select_python=args.select_python,
                    select_repo=args.select_repo,
                    checkpoint_dir=out_path,
                    progress_stream=None if args.quiet else sys.stderr,
                )
                reported_versions = sorted(
                    {r.model_version for r in exp2_res.decision_logs if r.model_version}
                )
                save_exp2_artifacts(
                    output_dir=out_path,
                    config={
                        "experiment": 2,
                        "dataset": ds_label,
                        "split": split_name,
                        "seeds": seeds,
                        "window_size": win_size,
                        "eval_horizon": args.eval_horizon,
                        "history_size": args.history_size,
                        "detector": args.detector,
                        "adwin_delta": adwin_delta,
                        "ztest_window": args.ztest_window,
                        "ztest_alpha": args.ztest_alpha,
                        "thresholds": {"best_recent_error": err_tau, "statistical_distance": dist_tau},
                        "prompt_hashes": prompt_hashes,
                        "llm_backend": args.llm_backend,
                        "model": args.model,
                        "reported_model_versions": reported_versions,
                        "base_url": args.base_url,
                        "reasoning_effort": args.reasoning_effort,
                        "rpm_limit": args.rpm,
                        "tpm_limit": args.tpm,
                        "min_request_interval_sec": args.min_request_interval,
                        "local_inference": local_inference or None,
                    },
                    result=exp2_res,
                )
                export_run_report(out_path)
                print(
                    f"\n[Exp2 | {ds_label} | split={split_name} | w={win_size} | "
                    f"detector={args.detector}(delta={adwin_delta})] Saved to: {out_path}"
                )
                print(format_exp2_table(exp2_res.aggregated))
                if exp2_res.paired_differences:
                    print("\nPaired per-seed differences (A - B):")
                    print(format_exp2_paired_table(exp2_res.paired_differences))
                continue

            out_path = (
                Path(args.resume_dir)
                if args.resume_dir
                else Path(args.output_dir) / f"{ds}_{split_name}_w{win_size}_{args.llm_backend}_{run_id}"
            )

            result = run_experiment1_multi_seed(
                dataset_name=ds_label,
                split_name=split_name,
                seeds=seeds,
                stream_builder=builder,
                selectors=selectors,
                window_size=win_size,
                eval_horizon=args.eval_horizon,
                history_sample_size=args.history_size,
                checkpoint_dir=out_path,
                progress_stream=None if args.quiet else sys.stderr,
            )

            reported_versions = sorted(
                {r.model_version for r in result.decision_logs if r.model_version}
            )
            save_multi_seed_artifacts(
                output_dir=out_path,
                config={
                    "dataset": ds_label,
                    "split": split_name,
                    "seeds": seeds,
                    "sequence": parsed_seq,
                    "window_size": win_size,
                    "eval_horizon": args.eval_horizon,
                    "history_size": args.history_size,
                    "float_decimals": args.float_decimals,
                    "thresholds": {"best_recent_error": err_tau, "statistical_distance": dist_tau},
                    "prompt_hashes": prompt_hashes,
                    "llm_backend": args.llm_backend,
                    "model": args.model,
                    "reported_model_versions": reported_versions,
                    "base_url": args.base_url,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "reasoning_effort": args.reasoning_effort,
                    "llm_timeout_sec": args.llm_timeout,
                    "rpm_limit": args.rpm,
                    "tpm_limit": args.tpm,
                    "min_request_interval_sec": args.min_request_interval,
                    "max_python_execs": args.max_python_execs,
                    "python_timeout_sec": args.python_timeout,
                    "local_inference": local_inference or None,
                },
                result=result,
            )
            export_run_report(out_path)

            print(
                f"\n[{ds_label} | split={split_name} | w={win_size} | seeds={seeds} | "
                f"tau_err={err_tau:.4f}, tau_dist={dist_tau:.4f}] Saved to: {out_path}"
            )
            print(format_multi_seed_table(result.aggregated))
            if result.paired_differences:
                print("\nPaired per-seed differences (A - B):")
                print(format_paired_table(result.paired_differences))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
