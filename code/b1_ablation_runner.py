from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from b1_advanced_runner import ABLATION_PROFILES, run_benchmark
from common.io_utils import write_json, write_jsonl
from common.path_utils import resolve_cli_path


DEFAULT_PROFILES = (
    "enhanced",
    "stateless",
    "no_compaction",
    "no_checkpoint",
    "static_prompt",
    "no_replan_degrade",
)


def _numeric_values(results: list[dict], field: str) -> list[float]:
    values: list[float] = []
    for result in results:
        metrics = result.get("metrics", {})
        value = metrics.get(field) if isinstance(metrics, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    return values


def _profile_summary(profile: str, report: dict) -> dict:
    scored = [item for item in report.get("results", []) if isinstance(item.get("score"), dict)]
    scores = [float(item["score"]["score"]) for item in scored]
    primary_answer_scores = [
        float(item["evaluation"]["primary"]["answer_score"])
        for item in scored
        if isinstance(item.get("evaluation"), dict)
        and isinstance(item["evaluation"].get("primary"), dict)
        and isinstance(item["evaluation"]["primary"].get("answer_score"), (int, float))
    ]
    summary: dict[str, Any] = {
        "profile": profile,
        "status": report.get("status"),
        "evaluation_version": report.get("evaluation_version"),
        "evaluation_gate": report.get("evaluation_gate"),
        "selected_count": report.get("selected_count"),
        "executed_count": len(scored),
        "passed_count": report.get("passed_count", 0),
        "pass_rate": report.get("pass_rate"),
        "strict_passed_count": report.get("strict_passed_count"),
        "strict_pass_rate": report.get("strict_pass_rate"),
        "mean_score": round(mean(scores), 6) if scores else None,
        "mean_primary_answer_score": (
            round(mean(primary_answer_scores), 6) if primary_answer_scores else None
        ),
        "mean_full_evidence_recall": report.get("advanced_summary", {}).get(
            "mean_full_evidence_recall"
        ),
        "full_evidence_complete_rate": report.get("advanced_summary", {}).get(
            "full_evidence_complete_rate"
        ),
        "benchmark_report_path": report.get("benchmark_report_path"),
    }
    for field in (
        "elapsed_ms",
        "llm_call_count",
        "tool_rounds_used",
        "cache_hits",
        "tool_retries",
        "full_chars",
        "model_chars",
        "summary_llm_call_count",
    ):
        values = _numeric_values(scored, field)
        summary[f"mean_{field}"] = round(mean(values), 3) if values else None
    return summary


def _delta(value: Any, baseline: Any) -> float | None:
    if not isinstance(value, (int, float)) or not isinstance(baseline, (int, float)):
        return None
    return round(float(value) - float(baseline), 6)


def run_ablation(
    benchmark_root: str,
    outdir: str,
    tools_config: str,
    memory_config: str,
    model_config: str,
    system_prompt: str,
    llm_mode: str,
    split: str | None = None,
    case_ids: list[str] | None = None,
    limit: int | None = None,
    profiles: list[str] | None = None,
    compaction_mode: str = "llm",
    max_turns: int = 4,
) -> dict:
    selected_profiles = list(profiles or DEFAULT_PROFILES)
    if not selected_profiles:
        raise ValueError("at least one ablation profile is required")
    if len(selected_profiles) != len(set(selected_profiles)):
        raise ValueError("ablation profiles must be unique")
    unknown = sorted(set(selected_profiles) - ABLATION_PROFILES)
    if unknown:
        raise ValueError(f"unknown ablation profiles: {', '.join(unknown)}")
    output_root = Path(outdir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    profile_reports: dict[str, dict] = {}
    summaries: list[dict] = []
    for profile in selected_profiles:
        report = run_benchmark(
            benchmark_root,
            str(output_root / profile),
            tools_config,
            memory_config,
            model_config,
            system_prompt,
            llm_mode,
            split=split,
            case_ids=case_ids,
            limit=limit,
            continue_on_error=True,
            max_turns=max_turns,
            compaction_mode=compaction_mode,
            ablation_profile=profile,
        )
        profile_reports[profile] = report
        summaries.append(_profile_summary(profile, report))

    baseline = next(
        (item for item in summaries if item["profile"] == "enhanced"),
        summaries[0],
    )
    for summary in summaries:
        summary["delta_vs_enhanced"] = {
            "pass_rate": _delta(summary.get("pass_rate"), baseline.get("pass_rate")),
            "strict_pass_rate": _delta(
                summary.get("strict_pass_rate"), baseline.get("strict_pass_rate")
            ),
            "mean_score": _delta(summary.get("mean_score"), baseline.get("mean_score")),
            "mean_primary_answer_score": _delta(
                summary.get("mean_primary_answer_score"),
                baseline.get("mean_primary_answer_score"),
            ),
            "mean_full_evidence_recall": _delta(
                summary.get("mean_full_evidence_recall"),
                baseline.get("mean_full_evidence_recall"),
            ),
            "mean_elapsed_ms": _delta(
                summary.get("mean_elapsed_ms"), baseline.get("mean_elapsed_ms")
            ),
            "mean_model_chars": _delta(
                summary.get("mean_model_chars"), baseline.get("mean_model_chars")
            ),
            "mean_tool_rounds_used": _delta(
                summary.get("mean_tool_rounds_used"), baseline.get("mean_tool_rounds_used")
            ),
        }

    report = {
        "status": "success",
        "split": split,
        "case_ids": list(case_ids or []),
        "limit": limit,
        "llm_mode": llm_mode,
        "compaction_mode": compaction_mode,
        "baseline_profile": baseline["profile"],
        "profile_count": len(summaries),
        "profiles": summaries,
        "profile_report_paths": {
            profile: value.get("benchmark_report_path")
            for profile, value in profile_reports.items()
        },
    }
    write_jsonl(summaries, output_root / "ablation_results.jsonl")
    report_path = output_root / "ablation_report.json"
    write_json(report, report_path)
    report["ablation_report_path"] = str(report_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run controlled B1 advanced ablations.")
    parser.add_argument("--benchmark_root", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--tools_config", required=True)
    parser.add_argument("--memory_config", required=True)
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--system_prompt", required=True)
    parser.add_argument("--llm_mode", choices=["mock", "prompt_json"], default="prompt_json")
    parser.add_argument("--split", choices=["development", "acceptance"])
    parser.add_argument("--case_id", action="append", dest="case_ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--profile", action="append", choices=sorted(ABLATION_PROFILES), dest="profiles")
    parser.add_argument("--compaction_mode", choices=["off", "deterministic", "llm"], default="llm")
    parser.add_argument("--max_turns", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_ablation(
            str(resolve_cli_path(args.benchmark_root)),
            str(resolve_cli_path(args.outdir)),
            str(resolve_cli_path(args.tools_config)),
            str(resolve_cli_path(args.memory_config)),
            str(resolve_cli_path(args.model_config)),
            str(resolve_cli_path(args.system_prompt)),
            args.llm_mode,
            split=args.split,
            case_ids=args.case_ids,
            limit=args.limit,
            profiles=args.profiles,
            compaction_mode=args.compaction_mode,
            max_turns=args.max_turns,
        )
        print(report["ablation_report_path"])
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
