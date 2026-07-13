from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common.path_utils import bootstrap_project_root


bootstrap_project_root()

from b3.context import ToolExecutionContext
from b3_tool_layer import execute_tool_calls, get_tools_schema
from common.io_utils import read_json, write_json
from common.path_utils import resolve_cli_path


def _decode(message: dict[str, Any]) -> dict[str, Any]:
    return json.loads(message["content"])


def _calculator_call(call_id: str) -> list[dict[str, Any]]:
    return [
        {
            "id": call_id,
            "name": "calculator",
            "args": {"expression": "21 * 2"},
        }
    ]


def _run_cache_case(
    tools_config: str,
    output_dir: Path,
    *,
    enabled: bool,
) -> dict[str, Any]:
    context = ToolExecutionContext(f"ablation-cache-{enabled}")
    reports = []
    for index in range(2):
        batch_id = f"cache-{enabled}-{index}"
        execute_tool_calls(
            _calculator_call(f"cache-{enabled}-{index}"),
            tools_config,
            "basic_tools",
            str(output_dir / str(index)),
            execution_context=context,
            enable_cache=enabled,
            batch_id=batch_id,
        )
        reports.append(context.get_batch_report(batch_id))
    return {
        "enabled": enabled,
        "metrics": context.metrics.snapshot(),
        "calls": [report["calls"][0] for report in reports],
    }


def run_ablation(tools_config: str, outdir: str) -> dict[str, Any]:
    output_dir = Path(outdir)
    cache_off = _run_cache_case(tools_config, output_dir / "cache" / "off", enabled=False)
    cache_on = _run_cache_case(tools_config, output_dir / "cache" / "on", enabled=True)

    checkpoint_context = ToolExecutionContext("ablation-checkpoint", cache_ttl_seconds=60)
    before = execute_tool_calls(
        _calculator_call("checkpoint-before"),
        tools_config,
        "basic_tools",
        str(output_dir / "checkpoint" / "before"),
        execution_context=checkpoint_context,
        enable_cache=True,
        batch_id="checkpoint-before",
    )[0]
    snapshot = checkpoint_context.snapshot()
    write_json(snapshot, output_dir / "checkpoint" / "context_snapshot.json")
    restored = ToolExecutionContext.restore(
        snapshot,
        expected_identity=snapshot["identity"],
        now_epoch_seconds=snapshot["saved_at_epoch_seconds"],
    )
    after = execute_tool_calls(
        _calculator_call("checkpoint-after"),
        tools_config,
        "basic_tools",
        str(output_dir / "checkpoint" / "after"),
        execution_context=restored,
        enable_cache=True,
        batch_id="checkpoint-after",
    )[0]
    checkpoint_report = restored.get_batch_report("checkpoint-after")

    mixed_context = ToolExecutionContext("ablation-mixed")
    mixed_messages = execute_tool_calls(
        [
            {"id": "mixed-ok-1", "name": "calculator", "args": {"expression": "6 * 7"}},
            {"id": "mixed-error", "name": "missing_tool", "args": {}},
            {"id": "mixed-ok-2", "name": "calculator", "args": {"expression": "84 / 2"}},
        ],
        tools_config,
        "basic_tools",
        str(output_dir / "mixed_batch"),
        execution_context=mixed_context,
        batch_id="mixed-batch",
    )
    mixed_report = mixed_context.get_batch_report("mixed-batch")

    manual_dir = output_dir / "schema" / "manual"
    auto_dir = output_dir / "schema" / "auto"
    manual_schema = get_tools_schema(
        tools_config, "all_tools", str(manual_dir), schema_mode="manual"
    )
    auto_schema = get_tools_schema(
        tools_config, "all_tools", str(auto_dir), schema_mode="auto"
    )
    schema_diff = read_json(auto_dir / "schema_diff_report.json")
    description_differences_retained = any(
        tool.get("description_mismatches") for tool in schema_diff.get("tools", [])
    )

    checks = {
        "cache_off_has_no_hits": cache_off["metrics"]["cache_hits"] == 0,
        "cache_on_hits_second_call": cache_on["metrics"]["cache_hits"] == 1
        and cache_on["calls"][1]["cache_hit"] is True,
        "checkpoint_cache_hit": checkpoint_report["calls"][0]["cache_hit"] is True,
        "checkpoint_rebinds_id": before["tool_call_id"] == "checkpoint-before"
        and after["tool_call_id"] == "checkpoint-after",
        "checkpoint_preserves_result": before["content"] == after["content"],
        "mixed_batch_isolated": [message["status"] for message in mixed_messages]
        == ["success", "error", "success"],
        "mixed_report_complete": len(mixed_report["calls"]) == 3,
        "schema_structure_matches": len(manual_schema) == len(auto_schema) == 9
        and schema_diff["structural_difference_count"] == 0,
        "schema_description_diff_reported": description_differences_retained,
    }
    report = {
        "status": "success" if all(checks.values()) else "error",
        "checks": checks,
        "cache": {"off": cache_off, "on": cache_on},
        "checkpoint": {
            "before_tool_call_id": before["tool_call_id"],
            "after_tool_call_id": after["tool_call_id"],
            "restored_metrics": restored.metrics.snapshot(),
            "batch_report": checkpoint_report,
            "snapshot_cache": snapshot["cache"],
        },
        "mixed_batch": {
            "statuses": [message["status"] for message in mixed_messages],
            "error_codes": [
                (_decode(message).get("error") or {}).get("code")
                for message in mixed_messages
            ],
            "batch_report": mixed_report,
        },
        "schema": {
            "manual_count": len(manual_schema),
            "auto_count": len(auto_schema),
            "structural_difference_count": schema_diff["structural_difference_count"],
            "description_differences_retained": description_differences_retained,
        },
    }
    write_json(report, output_dir / "ablation_report.json")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run deterministic B1/B3 ablation evidence.")
    parser.add_argument("--tools_config", required=True)
    parser.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_ablation(
            str(resolve_cli_path(args.tools_config)),
            str(resolve_cli_path(args.outdir)),
        )
        print(Path(args.outdir) / "ablation_report.json")
        return 0 if report["status"] == "success" else 1
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
