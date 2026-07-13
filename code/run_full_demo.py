from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from b1_agent_runtime import run_agent
from common.io_utils import read_json, write_json, write_text
from common.path_utils import resolve_cli_path


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _count_answer_points(answer: str) -> int:
    pattern = re.compile(r"^\s*(?:[-*]\s+|\d+\s*[.、)])", re.MULTILINE)
    return len(pattern.findall(answer))


def _evaluate_demo(result: dict, outdir: Path, expectations: dict) -> dict:
    if not isinstance(expectations, dict):
        raise ValueError("demo expectations must contain an object")
    answer = result.get("final_answer", "")
    tool_messages_path = outdir / "tool_messages.json"
    tool_messages = read_json(tool_messages_path) if tool_messages_path.is_file() else []
    selected_path = outdir / "selected_memory.json"
    selected = read_json(selected_path) if selected_path.is_file() else {}
    decisions = _read_jsonl(outdir / "memory_injection_decisions.jsonl")

    required_tool = expectations.get("required_tool")
    successful_tools = [
        message.get("name")
        for message in tool_messages
        if message.get("role") == "tool" and message.get("status") == "success"
    ]
    tool_check = {
        "required": required_tool,
        "successful_tools": successful_tools,
        "passed": required_tool is None or required_tool in successful_tools,
    }

    expected_points = expectations.get("required_point_count")
    actual_points = _count_answer_points(answer)
    point_check = {
        "expected": expected_points,
        "actual": actual_points,
        "passed": expected_points is None or actual_points == expected_points,
    }

    fact_checks = []
    for group in expectations.get("required_fact_groups", []):
        if not isinstance(group, dict) or not isinstance(group.get("all_of"), list):
            raise ValueError("each required_fact_group must contain an all_of array")
        missing = [term for term in group["all_of"] if term not in answer]
        fact_checks.append(
            {
                "name": group.get("name"),
                "required": group["all_of"],
                "missing": missing,
                "passed": not missing,
            }
        )

    stale_hits = [
        term for term in expectations.get("forbidden_stale_facts", []) if term in answer
    ]
    stale_check = {
        "forbidden": expectations.get("forbidden_stale_facts", []),
        "hits": stale_hits,
        "passed": not stale_hits,
    }

    loaded_ids = [
        document.get("memory_id")
        for document in selected.get("selected_memory_docs", [])
        if isinstance(document, dict)
    ]
    required_memory_ids = expectations.get("required_memory_ids", [])
    missing_memory_ids = [item for item in required_memory_ids if item not in loaded_ids]
    memory_load_check = {
        "required_ids": required_memory_ids,
        "loaded_ids": loaded_ids,
        "missing_ids": missing_memory_ids,
        "passed": not missing_memory_ids,
    }

    post_tool_decisions = [
        decision
        for decision in decisions
        if decision.get("phase") in {"tool_success", "tool_mixed"}
    ]
    require_suppression = bool(
        expectations.get("require_post_tool_memory_suppressed", False)
    )
    suppression_check = {
        "required": require_suppression,
        "post_tool_decisions": post_tool_decisions,
        "passed": (
            not require_suppression
            or bool(post_tool_decisions)
            and all(not decision.get("memory_injected") for decision in post_tool_decisions)
        ),
    }

    pipeline_check = {
        "actual": result.get("status"),
        "passed": result.get("status") == "success",
    }
    checks = {
        "pipeline": pipeline_check,
        "tool": tool_check,
        "point_count": point_check,
        "fact_groups": fact_checks,
        "forbidden_stale_facts": stale_check,
        "memory_loaded": memory_load_check,
        "post_tool_memory_suppressed": suppression_check,
    }
    passed = all(
        [
            pipeline_check["passed"],
            tool_check["passed"],
            point_check["passed"],
            stale_check["passed"],
            memory_load_check["passed"],
            suppression_check["passed"],
            all(check["passed"] for check in fact_checks),
        ]
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "pipeline_status": result.get("status"),
        "answer_acceptance_status": "PASS" if passed else "FAIL",
        "checks": checks,
    }


def _build_report(result: dict, outdir: Path, evaluation: dict | None = None) -> str:
    messages = read_json(outdir / "messages.json")
    trace = read_json(outdir / "trace.json")
    state_path = outdir / "agent_state_final.json"
    agent_state = read_json(state_path) if state_path.exists() else {}
    selected = read_json(outdir / "selected_memory.json")
    tools = read_json(outdir / "tools_schema.json")
    roles = " -> ".join(message["role"] for message in messages)
    files = sorted(
        path.relative_to(outdir).as_posix()
        for path in outdir.rglob("*")
        if path.is_file()
    )
    acceptance_status = evaluation.get("status") if evaluation else "NOT_RUN"
    return (
        "# Full Agent Demo Report\n\n"
        f"- Conversation: `{result['conversation_id']}`\n"
        f"- Pipeline status: `{trace['status']}`\n"
        f"- Answer acceptance: `{acceptance_status}`\n"
        f"- Message flow: `{roles}`\n"
        f"- Tool rounds: `{trace['tool_rounds_used']}`\n"
        f"- LLM calls: `{trace['llm_call_count']}`\n"
        f"- User turns: `{len(trace.get('user_turn_results', []))}` / `{trace.get('user_turn_count', 1)}`\n"
        f"- Prompt version: `{trace.get('prompt_state', {}).get('version', 1)}`\n"
        f"- Full/model messages: `{trace.get('full_message_count', len(messages))}` / `{trace.get('model_message_count', len(messages))}`\n"
        f"- History compaction: `{trace.get('history_compaction', {}).get('source', 'off')}`\n"
        f"- Memory injection: `{trace.get('memory_injection_mode', 'legacy')}`\n"
        f"- AgentState phase: `{agent_state.get('phase', 'disabled')}`\n"
        f"- State transitions: `{len(trace.get('state_history', []))}`\n"
        f"- Loaded memory documents: `{len(selected['selected_memory_docs'])}`\n"
        f"- Available tools: `{len(tools)}`\n\n"
        "## Final Answer\n\n"
        f"{result['final_answer']}\n\n"
        "## Output Files\n\n"
        + "\n".join(f"- `{path}`" for path in files)
        + "\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the complete local Agent demonstration.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--tools_config", required=True)
    parser.add_argument("--memory_config", required=True)
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--llm_mode", choices=["mock", "prompt_json"], required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--expectations")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        outdir = resolve_cli_path(args.outdir)
        result = run_agent(
            str(resolve_cli_path(args.input)),
            str(resolve_cli_path(args.tools_config)),
            str(resolve_cli_path(args.memory_config)),
            str(resolve_cli_path(args.model_config)),
            str(outdir),
            args.llm_mode,
        )
        evaluation = None
        if args.expectations:
            evaluation = _evaluate_demo(
                result,
                outdir,
                read_json(resolve_cli_path(args.expectations)),
            )
            write_json(evaluation, outdir / "demo_evaluation.json")
        write_text(_build_report(result, outdir, evaluation), outdir / "demo_report.md")
        print(outdir / "demo_report.md")
        return 0 if evaluation is None or evaluation["status"] == "PASS" else 2
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
