from __future__ import annotations

import argparse
import re
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any

from b1_agent_runtime import run_agent
from common.io_utils import append_jsonl, read_json, write_json, write_text
from common.logging_utils import now_iso
from common.path_utils import resolve_cli_path, resolve_from_file


TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


def _resolve_optional_path(raw_path: Any, source_file: Path) -> str | None:
    if raw_path is None:
        return None
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("batch configuration paths must be non-empty strings or null")
    return str(resolve_from_file(raw_path, source_file))


def _task_output_dir(output_root: Path, task: dict) -> Path:
    raw_subdir = task.get("output_subdir", f"tasks/{task['task_id']}")
    if not isinstance(raw_subdir, str) or not raw_subdir:
        raise ValueError(f"task {task['task_id']} output_subdir must be a non-empty string")
    path = (output_root / raw_subdir).resolve()
    try:
        path.relative_to(output_root.resolve())
    except ValueError as exc:
        raise ValueError(f"task {task['task_id']} output_subdir escapes batch output root") from exc
    return path


def _load_runtime_preview(task: dict, batch_file: Path) -> tuple[dict, Path | None]:
    has_path = "input_path" in task
    has_inline = "runtime_input" in task
    if has_path == has_inline:
        raise ValueError(
            f"task {task.get('task_id')} requires exactly one of input_path or runtime_input"
        )
    if has_path:
        if not isinstance(task["input_path"], str) or not task["input_path"]:
            raise ValueError(f"task {task.get('task_id')} input_path must be a non-empty string")
        input_path = resolve_from_file(task["input_path"], batch_file)
        runtime_input = read_json(input_path)
        if not isinstance(runtime_input, dict):
            raise ValueError(f"task {task.get('task_id')} input must contain an object")
        return runtime_input, input_path
    runtime_input = task["runtime_input"]
    if not isinstance(runtime_input, dict):
        raise ValueError(f"task {task.get('task_id')} runtime_input must be an object")
    return deepcopy(runtime_input), None


def _prepare_tasks(payload: dict, batch_file: Path, output_root: Path) -> list[dict]:
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("batch input requires a non-empty tasks array")
    defaults = payload.get("defaults", {})
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, dict):
        raise ValueError("batch defaults must be an object")

    prepared: list[dict] = []
    task_ids: set[str] = set()
    conversation_ids: set[str] = set()
    output_paths: set[str] = set()
    for index, raw_task in enumerate(tasks):
        if not isinstance(raw_task, dict):
            raise ValueError(f"tasks[{index}] must be an object")
        task = deepcopy(raw_task)
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not TASK_ID_PATTERN.fullmatch(task_id):
            raise ValueError(f"tasks[{index}].task_id must match {TASK_ID_PATTERN.pattern}")
        if task_id in task_ids:
            raise ValueError(f"duplicate batch task_id: {task_id}")
        runtime_input, existing_input_path = _load_runtime_preview(task, batch_file)
        conversation_id = runtime_input.get("conversation_id")
        if not isinstance(conversation_id, str) or not conversation_id:
            raise ValueError(f"task {task_id} runtime input requires conversation_id")
        if conversation_id in conversation_ids:
            raise ValueError(f"duplicate batch conversation_id: {conversation_id}")
        task_output = _task_output_dir(output_root, task)
        output_key = str(task_output).casefold()
        if output_key in output_paths:
            raise ValueError(f"duplicate batch output path: {task_output}")
        prepared.append(
            {
                "task_id": task_id,
                "conversation_id": conversation_id,
                "runtime_input": runtime_input,
                "existing_input_path": existing_input_path,
                "output_dir": task_output,
                "tools_config": _resolve_optional_path(
                    task.get("tools_config", defaults.get("tools_config")), batch_file
                ),
                "memory_config": _resolve_optional_path(
                    task.get("memory_config", defaults.get("memory_config")), batch_file
                ),
                "model_config": _resolve_optional_path(
                    task.get("model_config", defaults.get("model_config")), batch_file
                ),
                "llm_mode": task.get("llm_mode", defaults.get("llm_mode")),
            }
        )
        task_ids.add(task_id)
        conversation_ids.add(conversation_id)
        output_paths.add(output_key)
    return prepared


def run_batch(batch_input_path: str, outdir: str) -> dict:
    started = perf_counter()
    batch_file = Path(batch_input_path).resolve()
    output_root = Path(outdir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    payload = read_json(batch_file)
    if not isinstance(payload, dict):
        raise ValueError("batch input must contain an object")
    continue_on_error = payload.get("continue_on_error", False)
    if not isinstance(continue_on_error, bool):
        raise ValueError("continue_on_error must be boolean")
    prepared = _prepare_tasks(payload, batch_file, output_root)
    log_path = output_root / "batch_log.jsonl"
    write_text("", log_path)

    task_reports: list[dict] = []
    stopped_early = False
    for task in prepared:
        task_started = perf_counter()
        input_path = task["existing_input_path"]
        if input_path is None:
            input_path = output_root / "runtime_inputs" / f"{task['task_id']}.json"
            write_json(task["runtime_input"], input_path)
        try:
            result = run_agent(
                str(input_path),
                task["tools_config"],
                task["memory_config"],
                task["model_config"],
                str(task["output_dir"]),
                task["llm_mode"],
            )
            runtime_status = result.get("status", "unknown")
            task_status = "success" if runtime_status == "success" else "failed"
            error = None
        except Exception as exc:
            result = None
            runtime_status = "exception"
            task_status = "failed"
            error = {"type": type(exc).__name__, "message": str(exc)}
        record = {
            "timestamp": now_iso(),
            "task_id": task["task_id"],
            "conversation_id": task["conversation_id"],
            "status": task_status,
            "runtime_status": runtime_status,
            "elapsed_ms": round((perf_counter() - task_started) * 1000, 3),
            "input_path": str(input_path),
            "output_dir": str(task["output_dir"]),
            "result": result,
            "error": error,
        }
        task_reports.append(record)
        append_jsonl(record, log_path)
        if task_status != "success" and not continue_on_error:
            stopped_early = True
            break

    success_count = sum(item["status"] == "success" for item in task_reports)
    failed_count = sum(item["status"] == "failed" for item in task_reports)
    skipped_count = len(prepared) - len(task_reports)
    status = "success" if failed_count == 0 else "partial" if continue_on_error else "failed"
    report = {
        "status": status,
        "continue_on_error": continue_on_error,
        "task_count": len(prepared),
        "executed_count": len(task_reports),
        "success_count": success_count,
        "failed_count": failed_count,
        "skipped_count": skipped_count,
        "stopped_early": stopped_early,
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
        "tasks": task_reports,
        "batch_log_path": str(log_path),
    }
    report_path = output_root / "batch_report.json"
    write_json(report, report_path)
    report["batch_report_path"] = str(report_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run isolated B1 tasks sequentially.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_batch(str(resolve_cli_path(args.input)), str(resolve_cli_path(args.outdir)))
        print(report["batch_report_path"])
        return 0 if report["status"] in {"success", "partial"} else 1
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
