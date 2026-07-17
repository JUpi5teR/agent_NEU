from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from common.io_utils import append_jsonl, read_json, read_text, read_yaml, write_json, write_text
from common.logging_utils import now_iso
from common.path_utils import resolve_cli_path, resolve_from_file
from common.schemas import validate_ai_message


DEFAULT_RETRY_POLICY = {
    "max_attempts_per_tool": 1,
    "replan_on_tool_error": False,
    "degrade_on_failure": True,
}
DEFAULT_ABLATION = {
    "agent_state": True,
    "checkpoint": True,
    "retry_replan": True,
    "tool_context": True,
    "tool_cache": True,
    "tool_retry": True,
    "replan": True,
    "history_compaction": True,
    "conversation_history": True,
    "prompt_dynamic": True,
}
DEFAULT_HISTORY_COMPACTION = {
    "enabled": False,
    "trigger_chars": 12_000,
    "target_chars": 4_000,
    "preserve_recent_turns": 2,
    "mode": "llm",
    "fallback": "deterministic",
}
TERMINAL_PHASES = {"DONE", "DEGRADED_DONE", "FAILED"}
PROMPT_VARIANTS = {
    "default": "",
    "chinese": "请使用中文回答当前及后续用户请求。",
    "english": "Respond to the current and subsequent user requests in English.",
    "bilingual": "Answer in both Chinese and English, with clearly separated language sections.",
    "batch_json": "Return the answer as valid JSON. Do not wrap the JSON in Markdown fences.",
    "json_translation": (
        "Return only valid JSON with keys source_text, translated_text, source_language, "
        "and target_language. Do not add Markdown or explanatory text."
    ),
}
MEMORY_INJECTION_MODES = {"legacy", "off", "phase_aware"}
TOOL_SUCCESS_MEMORY_RULE = (
    "The current user turn has a successful ToolMessage. For facts obtained by that "
    "tool, the latest successful ToolMessage is authoritative. Answer from that "
    "ToolMessage, not from retrieved memory or an earlier answer. Follow the current "
    "user's requested language, format, and number of points. If the user requests a "
    "specific number of items, output exactly that many explicitly numbered items, one "
    "item per line."
)
TOOL_ERROR_MEMORY_RULE = (
    "The current user turn has a failed ToolMessage. Explain the current tool failure "
    "and do not replace the missing result with retrieved memory or claim that the tool "
    "succeeded."
)
TOOL_MIXED_MEMORY_RULE = (
    "The current user turn has both successful and failed ToolMessages. Use successful "
    "ToolMessages as the authoritative source for their results, report relevant failures, "
    "and do not replace either with retrieved memory or earlier answers. If the user "
    "requests a specific number of items, output exactly that many explicitly numbered "
    "items, one item per line."
)
POST_TOOL_USER_FORMAT_RULE = (
    "Output contract for this response: when the current request asks for points or "
    "items, do not combine them into a paragraph. Use an explicitly numbered list, "
    "with exactly the requested number of items and one item per line."
)


@dataclass
class AgentState:
    phase: str
    conversation_id: str
    execution_mode: str
    toolset: str
    messages: list[dict] = field(default_factory=list)
    selected_memory: dict = field(default_factory=dict)
    tools_schema_summary: dict = field(default_factory=dict)
    llm_call_count: int = 0
    tool_rounds_used: int = 0
    max_turns: int = 0
    turns: list[dict] = field(default_factory=list)
    retry_counts: dict[str, int] = field(default_factory=dict)
    tool_execution_summary: dict = field(default_factory=dict)
    tool_batch_state: dict | None = None
    context_restored: bool = False
    checkpoint_path: str | None = None
    warnings: list[str] = field(default_factory=list)
    error: dict | None = None
    final_answer: str = ""
    current_user_turn_index: int = 0
    current_user_turn_id: str | int | None = None
    user_turn_results: list[dict] = field(default_factory=list)
    completed_user_turn_ids: list[str | int] = field(default_factory=list)
    total_llm_calls: int = 0
    total_tool_calls: int = 0
    active_plan: dict = field(default_factory=dict)
    step_progress: list[dict] = field(default_factory=list)
    current_step_id: str | int | None = None
    route_history: list[dict] = field(default_factory=list)
    prompt_state: dict = field(default_factory=dict)
    prompt_history: list[dict] = field(default_factory=list)
    history_compaction: dict = field(default_factory=dict)
    full_message_count: int = 0
    model_message_count: int = 0


def _is_enabled(runtime: dict, field: str, ablation_key: str) -> bool:
    return bool(runtime.get(field, False)) and bool(runtime.get("ablation", {}).get(ablation_key, True))


def _retry_enabled(runtime: dict) -> bool:
    return bool(runtime.get("ablation", {}).get("retry_replan", True))


def _replan_enabled(runtime: dict) -> bool:
    return bool(runtime.get("ablation", {}).get("replan", True))


def _error_payload(exc: Exception) -> dict:
    return {"type": type(exc).__name__, "message": str(exc)}


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _summarize_memory(selected_memory: dict | None) -> dict:
    if not isinstance(selected_memory, dict):
        return {"status": "missing", "selected_count": 0, "memory_ids": []}
    docs = selected_memory.get("selected_memory_docs", [])
    if not isinstance(docs, list):
        docs = []
    return {
        "status": selected_memory.get("status"),
        "query": selected_memory.get("query"),
        "selected_count": len(docs),
        "memory_ids": [doc.get("memory_id") for doc in docs if isinstance(doc, dict) and doc.get("memory_id")],
        "total_chars": selected_memory.get("total_chars"),
        "truncated": selected_memory.get("truncated"),
    }


def _summarize_tools_schema(tools_schema: list | None, schema_path: str | None = None) -> dict:
    if not isinstance(tools_schema, list):
        return {"tool_count": 0, "tools": [], "schema_path": schema_path}
    names = []
    for item in tools_schema:
        if isinstance(item, dict):
            function = item.get("function", {})
            if isinstance(function, dict) and function.get("name"):
                names.append(function["name"])
    return {"tool_count": len(tools_schema), "tools": names, "schema_path": schema_path}


def _summarize_ai_message(message: dict | None) -> dict:
    if not isinstance(message, dict):
        return {"present": False}
    tool_calls = message.get("tool_calls", [])
    return {
        "present": True,
        "content_chars": len(message.get("content", "")),
        "tool_call_count": len(tool_calls) if isinstance(tool_calls, list) else 0,
        "tool_call_ids": [call.get("id") for call in tool_calls if isinstance(call, dict)],
        "metadata_keys": sorted(message.get("metadata", {}).keys()) if isinstance(message.get("metadata"), dict) else [],
    }


def _safe_json_loads(text: Any) -> Any:
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_conversation_turns(payload: dict) -> list[dict]:
    has_user_input = "user_input" in payload
    has_conversation_turns = "conversation_turns" in payload
    if has_user_input and has_conversation_turns:
        raise ValueError("user_input and conversation_turns cannot both be provided")
    if not has_user_input and not has_conversation_turns:
        raise ValueError("runtime input requires user_input or conversation_turns")

    if has_user_input:
        user_input = payload["user_input"]
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input must be a non-empty string")
        variant = payload.get("system_prompt_variant", "default")
        action = (
            {"operation": "keep"}
            if variant == "default"
            else {"operation": "replace", "variant": variant}
        )
        return [{"turn_id": 1, "content": user_input.strip(), "prompt_action": action}]

    raw_turns = payload["conversation_turns"]
    if not isinstance(raw_turns, list) or not raw_turns:
        raise ValueError("conversation_turns must be a non-empty array")
    prompt_operations = payload.get("prompt_operations", [])
    if prompt_operations is None:
        prompt_operations = []
    if not isinstance(prompt_operations, list):
        raise ValueError("prompt_operations must be an array")
    operations_by_turn: dict[int, dict] = {}
    for operation in prompt_operations:
        if not isinstance(operation, dict) or "turn_id" not in operation:
            raise ValueError("each prompt_operations item requires turn_id")
        turn_id = operation["turn_id"]
        if turn_id in operations_by_turn:
            raise ValueError(f"duplicate prompt operation for turn_id: {turn_id}")
        operations_by_turn[turn_id] = {key: deepcopy(value) for key, value in operation.items() if key != "turn_id"}

    normalized: list[dict] = []
    previous_turn_id = 0
    seen_turn_ids: set[int] = set()
    for index, raw_turn in enumerate(raw_turns):
        if not isinstance(raw_turn, dict):
            raise ValueError(f"conversation_turns[{index}] must be an object")
        turn_id = raw_turn.get("turn_id")
        if not isinstance(turn_id, int) or isinstance(turn_id, bool) or turn_id < 1:
            raise ValueError(f"conversation_turns[{index}].turn_id must be a positive integer")
        if turn_id in seen_turn_ids:
            raise ValueError(f"duplicate conversation turn_id: {turn_id}")
        if turn_id <= previous_turn_id:
            raise ValueError("conversation turn_id values must be strictly increasing")
        content = raw_turn.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"conversation_turns[{index}].content must be a non-empty string")
        role = raw_turn.get("role", "user")
        if role != "user":
            raise ValueError(f"conversation_turns[{index}].role must be user")
        inline_action = raw_turn.get("prompt_action")
        mapped_action = operations_by_turn.pop(turn_id, None)
        if inline_action is not None and mapped_action is not None:
            raise ValueError(f"turn_id {turn_id} has both prompt_action and prompt_operations entry")
        action = deepcopy(inline_action if inline_action is not None else mapped_action)
        if action is None and index == 0 and payload.get("system_prompt_variant", "default") != "default":
            action = {
                "operation": "replace",
                "variant": payload["system_prompt_variant"],
            }
        if action is None:
            action = {"operation": "keep"}
        if (
            action.get("operation", "keep") == "keep"
            and action.get("variant") == "default"
            and action.get("text") is None
            and action.get("path") is None
        ):
            action = {"operation": "keep"}
        _validate_prompt_action(action, f"conversation_turns[{index}].prompt_action")
        normalized.append(
            {
                "turn_id": turn_id,
                "content": content.strip(),
                "prompt_action": action,
            }
        )
        previous_turn_id = turn_id
        seen_turn_ids.add(turn_id)
    if operations_by_turn:
        unknown = ", ".join(str(item) for item in sorted(operations_by_turn))
        raise ValueError(f"prompt_operations reference unknown turn_id values: {unknown}")
    return normalized


def _validate_prompt_action(action: Any, field_path: str) -> None:
    if not isinstance(action, dict):
        raise ValueError(f"{field_path} must be an object")
    unknown = set(action) - {"operation", "variant", "text", "path"}
    if unknown:
        raise ValueError(f"{field_path} contains unknown fields: {', '.join(sorted(unknown))}")
    operation = action.get("operation", "keep")
    if operation not in {"keep", "append", "replace"}:
        raise ValueError(f"{field_path}.operation must be keep, append, or replace")
    variant = action.get("variant")
    if variant is not None and variant not in PROMPT_VARIANTS:
        raise ValueError(f"{field_path}.variant is unknown: {variant}")
    text = action.get("text")
    path = action.get("path")
    if text is not None and (not isinstance(text, str) or not text.strip()):
        raise ValueError(f"{field_path}.text must be a non-empty string")
    if path is not None and (not isinstance(path, str) or not path.strip()):
        raise ValueError(f"{field_path}.path must be a non-empty string")
    if text is not None and path is not None:
        raise ValueError(f"{field_path} cannot contain both text and path")
    if operation == "keep" and any(value is not None for value in (variant, text, path)):
        raise ValueError(f"{field_path} keep cannot include variant, text, or path")
    if operation in {"append", "replace"} and all(value is None for value in (variant, text, path)):
        raise ValueError(f"{field_path} {operation} requires variant, text, or path")


def _prompt_action_content(action: dict, input_file: Path) -> tuple[str, str]:
    if action.get("text") is not None:
        return action["text"].strip(), "inline"
    if action.get("path") is not None:
        prompt_path = resolve_from_file(action["path"], input_file)
        return read_text(prompt_path).strip(), str(prompt_path)
    variant = action.get("variant", "default")
    return PROMPT_VARIANTS[variant], f"variant:{variant}"


def _effective_prompt_action(runtime: dict, turn_index: int, action: dict) -> dict:
    if turn_index > 0 and not runtime.get("ablation", {}).get("prompt_dynamic", True):
        return {"operation": "keep"}
    return action


def _compose_system_prompt(task_prompt: str, memory_context: str) -> str:
    parts = [task_prompt.strip()]
    if memory_context.strip():
        parts.append(memory_context.strip())
    return "\n\n".join(part for part in parts if part)


def _apply_prompt_action(
    action: dict,
    input_file: Path,
    base_task_prompt: str,
    active_task_prompt: str,
    memory_context: str,
    turn_id: int,
    prompt_history: list[dict],
) -> tuple[str, str, dict]:
    operation = action.get("operation", "keep")
    source = "current"
    if operation == "keep":
        next_task_prompt = active_task_prompt
    else:
        action_content, source = _prompt_action_content(action, input_file)
        if operation == "replace":
            if source.startswith("variant:"):
                next_task_prompt = "\n\n".join(
                    part for part in (base_task_prompt.strip(), action_content.strip()) if part
                )
            else:
                next_task_prompt = action_content or base_task_prompt
        else:
            next_task_prompt = "\n\n".join(
                part for part in (active_task_prompt.strip(), action_content.strip()) if part
            )
    version = len(prompt_history) + 1
    full_prompt = _compose_system_prompt(next_task_prompt, memory_context)
    record = {
        "version": version,
        "effective_turn_id": turn_id,
        "operation": operation,
        "variant": action.get("variant"),
        "source": source,
        "task_prompt_sha256": _sha256_text(next_task_prompt),
        "memory_context_sha256": _sha256_text(memory_context),
        "system_prompt_sha256": _sha256_text(full_prompt),
    }
    prompt_history.append(deepcopy(record))
    return next_task_prompt, full_prompt, record


def _replay_task_prompt(
    conversation_turns: list[dict],
    through_index: int,
    input_file: Path,
    base_task_prompt: str,
    prompt_dynamic: bool = True,
) -> str:
    active_task_prompt = base_task_prompt
    for turn_index, turn in enumerate(conversation_turns[: through_index + 1]):
        if turn_index > 0 and not prompt_dynamic:
            continue
        action = turn["prompt_action"]
        operation = action.get("operation", "keep")
        if operation == "keep":
            continue
        action_content, source = _prompt_action_content(action, input_file)
        if operation == "replace":
            if source.startswith("variant:"):
                active_task_prompt = "\n\n".join(
                    part for part in (base_task_prompt.strip(), action_content.strip()) if part
                )
            else:
                active_task_prompt = action_content or base_task_prompt
        else:
            active_task_prompt = "\n\n".join(
                part for part in (active_task_prompt.strip(), action_content.strip()) if part
            )
    return active_task_prompt


def _messages_char_count(messages: list[dict]) -> int:
    return sum(len(json.dumps(message, ensure_ascii=False, sort_keys=True)) for message in messages)


def _compaction_boundary(messages: list[dict], preserve_recent_turns: int) -> int | None:
    user_positions = [
        index for index, message in enumerate(messages) if message.get("role") == "user"
    ]
    if len(user_positions) <= preserve_recent_turns:
        return None
    return user_positions[-preserve_recent_turns]


def _history_source_text(messages: list[dict]) -> str:
    blocks: list[str] = []
    for message in messages:
        role = message.get("role", "unknown")
        label = role
        if role == "tool":
            label = f"tool:{message.get('name', 'unknown')}:{_tool_message_status(message)}"
        content = message.get("content", "")
        if role == "tool":
            payload = _safe_json_loads(content)
            output = payload.get("output") if isinstance(payload, dict) else None
            if isinstance(output, dict) and isinstance(output.get("content"), str):
                content = output["content"]
            elif isinstance(payload, dict):
                content = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, sort_keys=True)
        blocks.append(f"[{label}]\n{content.strip()}")
    return "\n\n".join(blocks)


def _query_relevant_history_extract(source_text: str, query: str, limit: int) -> str:
    stopwords = {
        "about", "after", "again", "answer", "based", "current", "does", "from",
        "have", "into", "previous", "question", "same", "that", "their", "them",
        "this", "using", "what", "when", "where", "which", "with", "would", "your",
    }
    terms = {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", query)
        if len(token) >= 3 and token.lower() not in stopwords
    }
    if not terms:
        return ""
    candidates: list[tuple[int, int, str]] = []
    for index, raw_line in enumerate(source_text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        lowered = line.lower()
        score = sum(1 for term in terms if term in lowered)
        if score:
            candidates.append((score, index, line[:1200]))
    selected = sorted(candidates, key=lambda item: (-item[0], item[1]))[:20]
    selected.sort(key=lambda item: item[1])
    return _truncate_with_edges("\n".join(item[2] for item in selected), limit)


def _truncate_with_edges(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n...[middle omitted by deterministic fallback]...\n"
    available = max(0, limit - len(marker))
    head = available // 2
    tail = available - head
    return text[:head] + marker + text[-tail:]


def _deterministic_history_summary(messages: list[dict], target_chars: int) -> str:
    source = _history_source_text(messages)
    header = (
        "Deterministic history extract. Treat it as prior conversation evidence; "
        "the full protocol transcript remains in messages_full.jsonl.\n"
    )
    return header + _truncate_with_edges(source, max(1, target_chars - len(header)))


def _summary_with_extract(summary: str, relevant_extract: str, target_chars: int) -> str:
    if not relevant_extract:
        return _truncate_with_edges(summary, target_chars)
    extract_block = "Query-relevant source extracts:\n" + relevant_extract
    summary_budget = max(1, target_chars - len(extract_block) - 2)
    combined = _truncate_with_edges(summary, summary_budget) + "\n\n" + extract_block
    return combined[:target_chars]


def _model_messages_with_summary(
    messages: list[dict],
    boundary: int,
    summary: str,
) -> list[dict]:
    summary_message = {
        "role": "system",
        "content": "[B1_HISTORY_SUMMARY]\n" + summary.strip(),
    }
    return [deepcopy(messages[0]), summary_message] + deepcopy(messages[boundary:])


def _sync_b4_execution_state(
    state: AgentState | None,
    ai_message: dict,
    user_turn_id: int,
    llm_call_index: int,
    warnings: list[str],
) -> None:
    if state is None:
        return
    plan = ai_message.get("plan")
    if plan is not None:
        if isinstance(plan, dict):
            state.active_plan = deepcopy(plan)
            raw_steps = plan.get("steps", [])
            if isinstance(raw_steps, list):
                state.step_progress = [deepcopy(step) for step in raw_steps if isinstance(step, dict)]
                pending = next(
                    (
                        step
                        for step in state.step_progress
                        if step.get("status") not in {"success", "completed", "done", "skipped"}
                    ),
                    None,
                )
                state.current_step_id = pending.get("step_id", pending.get("id")) if pending else None
            else:
                warning = "B4 plan.steps is not an array; step progress was not updated"
                if warning not in warnings:
                    warnings.append(warning)
        else:
            warning = "B4 plan is not an object; plan state was not updated"
            if warning not in warnings:
                warnings.append(warning)
    metadata = ai_message.get("metadata")
    if metadata is None:
        return
    if not isinstance(metadata, dict):
        warning = "B4 metadata is not an object; route state was not updated"
        if warning not in warnings:
            warnings.append(warning)
        return
    route_keys = (
        "route",
        "route_chain",
        "complexity",
        "route_reason",
        "route_source",
        "tool_recall",
        "goal_analysis",
        "reflection",
    )
    route_record = {key: deepcopy(metadata[key]) for key in route_keys if key in metadata}
    if route_record:
        route_record.update(
            {
                "user_turn_id": user_turn_id,
                "llm_call_index": llm_call_index,
                "timestamp": now_iso(),
            }
        )
        state.route_history.append(route_record)


def _tool_message_status(message: dict) -> str:
    status = message.get("status")
    if status in {"success", "error"}:
        return status
    payload = _safe_json_loads(message.get("content"))
    if isinstance(payload, dict) and payload.get("status") in {"success", "error"}:
        return payload["status"]
    return "success"


def _tool_message_summary(message: dict) -> dict:
    payload = _safe_json_loads(message.get("content"))
    summary = {
        "tool_call_id": message.get("tool_call_id"),
        "name": message.get("name"),
        "status": _tool_message_status(message),
    }
    if isinstance(payload, dict):
        summary["latency_ms"] = payload.get("latency_ms")
        if isinstance(payload.get("error"), dict):
            summary["error"] = payload["error"]
        output = payload.get("output")
        if isinstance(output, dict):
            summary["output_keys"] = sorted(output.keys())
            if "source" in output:
                summary["source"] = output["source"]
    return summary


def _record_module_call(
    module_calls: list[dict],
    module: str,
    action: str,
    input_summary: dict,
    status: str,
    started: float,
    output_summary: dict | None = None,
    output_path: str | None = None,
    error: dict | None = None,
) -> None:
    record = {
        "timestamp": now_iso(),
        "module": module,
        "action": action,
        "input": input_summary,
        "status": status,
        "latency_ms": round((perf_counter() - started) * 1000, 3),
    }
    if output_summary is not None:
        record["output"] = output_summary
    if output_path:
        record["output_path"] = output_path
    if error:
        record["error"] = error
    module_calls.append(record)


def _transition(
    state: AgentState | None,
    state_history: list[dict],
    to_phase: str,
    reason: str,
    turn_index: int | None = None,
    started: float | None = None,
) -> None:
    """Record an externally auditable B1 phase transition."""
    if state is None:
        return
    previous = state.phase
    state.phase = to_phase
    state_history.append(
        {
            "from": previous,
            "to": to_phase,
            "reason": reason,
            "turn_index": turn_index,
            "timestamp": now_iso(),
            "latency_ms": round((perf_counter() - started) * 1000, 3) if started else 0.0,
        }
    )


def _sync_state(
    state: AgentState | None,
    messages: list[dict],
    selected_memory: dict | None,
    tools_schema: list | None,
    llm_calls: int,
    tool_rounds: int,
    turns: list[dict],
    warnings: list[str],
    error: dict | None,
    final_answer: str,
    schema_path: str | None = None,
) -> None:
    if state is None:
        return
    state.messages = deepcopy(messages)
    state.full_message_count = len(messages)
    if state.model_message_count == 0:
        state.model_message_count = len(messages)
    state.selected_memory = _summarize_memory(selected_memory)
    state.tools_schema_summary = _summarize_tools_schema(tools_schema, schema_path)
    state.llm_call_count = llm_calls
    state.total_llm_calls = llm_calls
    state.tool_rounds_used = tool_rounds
    state.total_tool_calls = sum(1 for message in messages if message.get("role") == "tool")
    state.turns = deepcopy(turns)
    state.warnings = list(warnings)
    state.error = deepcopy(error)
    state.final_answer = final_answer


def _sync_tool_execution_state(state: AgentState | None, runtime: dict) -> None:
    if state is None:
        return
    context = runtime.get("_tool_execution_context")
    state.tool_execution_summary = (
        deepcopy(context.metrics.snapshot()) if context is not None else {}
    )
    state.tool_batch_state = deepcopy(runtime.get("_tool_batch_state"))


def _public_runtime_config(runtime: dict) -> dict:
    fields = [
        "conversation_id",
        "execution_mode",
        "toolset",
        "max_turns",
        "max_total_llm_calls",
        "max_total_tool_calls",
        "on_user_turn_error",
        "conversation_turns",
        "history_compaction",
        "memory_injection_mode",
        "execution_assets",
        "asset_fingerprints",
        "save_memory",
        "enable_agent_state",
        "enable_checkpoint",
        "resume_from_checkpoint",
        "retry_policy",
        "tool_execution",
        "ablation",
    ]
    return {field: deepcopy(runtime.get(field)) for field in fields}


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_text(payload)


def _runtime_checkpoint_identity(runtime: dict, input_file: Path) -> dict:
    prompt_path = resolve_from_file(runtime["system_prompt_path"], input_file)
    prompt_action_sources = []
    for turn in runtime["conversation_turns"]:
        action = turn["prompt_action"]
        source = {"turn_id": turn["turn_id"], "action": deepcopy(action)}
        if action.get("path"):
            action_path = resolve_from_file(action["path"], input_file)
            source["path_sha256"] = _sha256_text(read_text(action_path))
        prompt_action_sources.append(source)
    return {
        "conversation_turns_sha256": _canonical_sha256(runtime["conversation_turns"]),
        "base_system_prompt_sha256": _sha256_text(read_text(prompt_path)),
        "prompt_actions_sha256": _canonical_sha256(prompt_action_sources),
        "execution_assets_sha256": _canonical_sha256(runtime.get("execution_assets", {})),
        "asset_fingerprints": deepcopy(runtime.get("asset_fingerprints", {})),
        "execution_policy_sha256": _canonical_sha256(
            {
                "max_turns": runtime.get("max_turns"),
                "max_total_llm_calls": runtime.get("max_total_llm_calls"),
                "max_total_tool_calls": runtime.get("max_total_tool_calls"),
                "on_user_turn_error": runtime.get("on_user_turn_error"),
                "history_compaction": runtime.get("history_compaction"),
                "memory_injection_mode": runtime.get("memory_injection_mode"),
                "retry_policy": runtime.get("retry_policy"),
                "tool_execution": runtime.get("tool_execution"),
                "ablation": runtime.get("ablation"),
            }
        ),
    }


def _atomic_write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_checkpoint(
    state: AgentState | None,
    runtime: dict,
    output_dir: Path,
    messages: list[dict],
    turns: list[dict],
    selected_memory: dict | None,
    tools_schema: list | None,
    state_history: list[dict],
    checkpoints: list[dict],
    module_calls: list[dict],
    recovery: dict,
    enabled: bool,
) -> dict | None:
    """Persist enough B1 state to resume without repeating completed B1 steps."""
    if state is None or not enabled:
        return None
    _sync_tool_execution_state(state, runtime)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_path = checkpoint_dir / f"checkpoint_{len(checkpoints) + 1:03d}.json"
    state.checkpoint_path = _relative_path(checkpoint_path, output_dir)
    context = runtime.get("_tool_execution_context")
    context_snapshot = None
    if context is not None:
        execution_config = runtime.get("_resolved_tool_execution", {})
        context_config = execution_config.get("context", {})
        context_snapshot = context.snapshot(
            persist_cache=bool(
                execution_config.get("effective", {}).get("enable_cache", False)
            ),
            max_cache_entry_bytes=context_config.get(
                "snapshot_max_entry_bytes", 256_000
            ),
            max_cache_total_bytes=context_config.get(
                "snapshot_max_total_bytes", 2_000_000
            ),
        )
    payload = {
        "checkpoint_format_version": 3,
        "timestamp": now_iso(),
        "recent_phase": state.phase,
        "agent_state": asdict(state),
        "messages": deepcopy(messages),
        "turns": deepcopy(turns),
        "counters": {
            "llm_call_count": state.llm_call_count,
            "tool_rounds_used": state.tool_rounds_used,
            "retry_counts": deepcopy(state.retry_counts),
        },
        "runtime_config": _public_runtime_config(runtime),
        "runtime_identity": deepcopy(runtime.get("_checkpoint_identity", {})),
        "selected_memory_data": deepcopy(selected_memory),
        "tools_schema": deepcopy(tools_schema),
        "state_history": deepcopy(state_history),
        "checkpoints": deepcopy(checkpoints),
        "module_calls": deepcopy(module_calls),
        "recovery": deepcopy(recovery),
        "tool_execution_context": context_snapshot,
        "tool_batch_state": deepcopy(runtime.get("_tool_batch_state")),
        "history_compaction": deepcopy(state.history_compaction),
        "model_message_count": state.model_message_count,
    }
    _atomic_write_json(payload, checkpoint_path)
    record = {"phase": state.phase, "path": state.checkpoint_path, "timestamp": payload["timestamp"]}
    checkpoints.append(record)
    return record


def _resolve_checkpoint_path(raw_path: str, input_file: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    return resolve_from_file(raw_path, input_file)


def _load_resume_checkpoint(input_file: Path, runtime: dict) -> dict | None:
    """Load and validate a checkpoint before restoring mutable runtime state."""
    raw_path = runtime.get("resume_from_checkpoint")
    if not raw_path:
        return None
    checkpoint_path = _resolve_checkpoint_path(raw_path, input_file)
    payload = read_json(checkpoint_path)
    if not isinstance(payload, dict):
        raise ValueError("resume checkpoint must contain a JSON object")
    checkpoint_version = payload.get("checkpoint_format_version", 1)
    if checkpoint_version not in {1, 2, 3}:
        raise ValueError(f"unsupported B1 checkpoint format version: {checkpoint_version}")
    state_data = payload.get("agent_state")
    runtime_config = payload.get("runtime_config", {})
    if not isinstance(state_data, dict):
        raise ValueError("resume checkpoint missing agent_state")
    for field in ("conversation_id", "toolset", "execution_mode"):
        checkpoint_value = state_data.get(field, runtime_config.get(field))
        if checkpoint_value != runtime.get(field):
            raise ValueError(
                f"resume checkpoint {field} mismatch: checkpoint={checkpoint_value!r}, input={runtime.get(field)!r}"
            )
    if checkpoint_version == 3:
        expected_identity = payload.get("runtime_identity")
        current_identity = _runtime_checkpoint_identity(runtime, input_file)
        if not isinstance(expected_identity, dict):
            raise ValueError("B1 checkpoint v3 missing runtime_identity")
        for field in (
            "conversation_turns_sha256",
            "base_system_prompt_sha256",
            "prompt_actions_sha256",
            "execution_assets_sha256",
            "asset_fingerprints",
            "execution_policy_sha256",
        ):
            if expected_identity.get(field) != current_identity.get(field):
                raise ValueError(f"B1 checkpoint v3 identity mismatch: {field}")
    payload["_checkpoint_path"] = str(checkpoint_path)
    return payload


def _restore_state(payload: dict, runtime: dict) -> AgentState:
    state_data = payload.get("agent_state", {})
    state = AgentState(
        phase=state_data.get("phase", "INIT"),
        conversation_id=runtime["conversation_id"],
        execution_mode=runtime["execution_mode"],
        toolset=runtime["toolset"],
        max_turns=runtime["max_turns"],
    )
    for field_name in AgentState.__dataclass_fields__:
        if field_name in state_data:
            setattr(state, field_name, deepcopy(state_data[field_name]))
    return state


def _build_degraded_answer(reason: str, runtime: dict, selected_memory: dict | None, messages: list[dict]) -> str:
    successful_tools = []
    for message in messages:
        if message.get("role") == "tool" and _tool_message_status(message) == "success":
            successful_tools.append(_tool_message_summary(message))
    memory_summary = _summarize_memory(selected_memory)
    lines = [
        "【降级回答】B1 未能完成完整的模型-工具循环，以下内容基于已获得的上下文生成。",
        f"原因：{reason}",
        f"用户问题：{runtime.get('user_input', '')}",
        f"已加载记忆条数：{memory_summary.get('selected_count', 0)}",
        f"成功工具结果数：{len(successful_tools)}",
    ]
    if successful_tools:
        names = ", ".join(item.get("name", "unknown") for item in successful_tools)
        lines.append(f"可用工具结果：{names}")
    lines.append("建议：检查 trace.json 的 recovery 与 module_calls 字段后重新运行或调整配置。")
    return "\n".join(lines)


def _failure_status(error_type: str) -> str:
    mapping = {
        "LLMParseError": "llm_parse_error",
        "MaxTurnsExceeded": "max_turns_exceeded",
        "ToolExecutionError": "tool_execution_error",
    }
    return mapping.get(error_type, "failed")


def _finish_failure(
    error_type: str,
    message: str,
    runtime: dict,
    selected_memory: dict | None,
    messages: list[dict],
    recovery: dict,
) -> tuple[str, str, dict, str]:
    """Turn an exhausted retry path into either a marked degradation or failure."""
    terminal_error = {"type": error_type, "message": message}
    recovery["diagnostics"].append(terminal_error)
    if _retry_enabled(runtime) and runtime["retry_policy"]["degrade_on_failure"]:
        recovery["degraded"] = True
        recovery["degrade_reason"] = message
        return "degraded_done", _build_degraded_answer(message, runtime, selected_memory, messages), terminal_error, "DEGRADED_DONE"
    return _failure_status(error_type), message, terminal_error, "FAILED"


def _make_error_tool_message(tool_call: dict, exc: Exception, latency_ms: float = 0.0) -> dict:
    call_id = tool_call.get("id") or "unknown"
    name = tool_call.get("name") or "unknown"
    args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
    result = {
        "skill_name": name,
        "status": "error",
        "input": args,
        "output": None,
        "error": _error_payload(exc),
        "latency_ms": latency_ms,
    }
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": json.dumps(result, ensure_ascii=False, separators=(",", ":")),
        "status": "error",
    }


def _make_uncertain_tool_message(tool_call: dict) -> dict:
    call_id = tool_call.get("id") or "unknown"
    name = tool_call.get("name") or "unknown"
    args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
    result = {
        "skill_name": name,
        "status": "error",
        "input": args,
        "output": None,
        "error": {
            "code": "EXECUTION_STATE_UNCERTAIN",
            "message": "previous execution may have started; non-read-only call was not replayed",
            "category": "recovery",
            "retryable": False,
        },
        "latency_ms": 0.0,
    }
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": json.dumps(result, ensure_ascii=False, separators=(",", ":")),
        "status": "error",
    }


def _batch_is_replay_safe(tool_calls: list[dict], tools_file: Path | None) -> bool:
    if tools_file is None:
        return True
    config = read_yaml(tools_file)
    definitions = config.get("tools", {}) if isinstance(config, dict) else {}
    for call in tool_calls:
        definition = definitions.get(call.get("name"), {})
        if not (
            isinstance(definition, dict)
            and definition.get("deterministic") is True
            and definition.get("read_only") is True
            and definition.get("idempotent") is True
        ):
            return False
    return True


def _validate_runtime_input(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("runtime_input.json must contain an object")
    execution_mode = payload.setdefault("execution_mode", "integrated")
    if execution_mode not in {"integrated", "fixture"}:
        raise ValueError("execution_mode must be integrated or fixture")
    required = ["conversation_id", "system_prompt_path", "toolset", "max_turns", "save_memory"]
    missing = [field for field in required if field not in payload]
    if missing:
        raise ValueError(f"runtime input missing: {', '.join(missing)}")
    if not isinstance(payload["conversation_id"], str) or not payload["conversation_id"]:
        raise ValueError("conversation_id must be a non-empty string")
    system_prompt_variant = payload.get("system_prompt_variant", "default")
    if system_prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"system_prompt_variant is unknown: {system_prompt_variant}")
    payload["system_prompt_variant"] = system_prompt_variant
    conversation_turns = _normalize_conversation_turns(payload)
    payload["conversation_turns"] = conversation_turns
    payload["user_input"] = conversation_turns[0]["content"]
    if not isinstance(payload["max_turns"], int) or isinstance(payload["max_turns"], bool) or payload["max_turns"] < 1:
        raise ValueError("max_turns must be a positive integer")
    if payload["save_memory"] not in {"none", "conversation", "global"}:
        raise ValueError("save_memory must be none, conversation, or global")
    memory_injection_mode = payload.setdefault("memory_injection_mode", "legacy")
    if memory_injection_mode not in MEMORY_INJECTION_MODES:
        raise ValueError(
            "memory_injection_mode must be legacy, off, or phase_aware"
        )
    default_llm_limit = len(conversation_turns) * (payload["max_turns"] + 2)
    default_tool_limit = len(conversation_turns) * payload["max_turns"] * 8
    payload.setdefault("max_total_llm_calls", max(default_llm_limit, 4))
    payload.setdefault("max_total_tool_calls", max(default_tool_limit, 8))
    for field_name in ("max_total_llm_calls", "max_total_tool_calls"):
        value = payload[field_name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{field_name} must be a positive integer")
    payload.setdefault("on_user_turn_error", "stop")
    if payload["on_user_turn_error"] not in {"stop", "degrade_continue", "continue"}:
        raise ValueError("on_user_turn_error must be stop, degrade_continue, or continue")
    raw_compaction = payload.get("history_compaction", {})
    if raw_compaction is None:
        raw_compaction = {}
    if not isinstance(raw_compaction, dict):
        raise ValueError("history_compaction must be an object")
    unknown_compaction = set(raw_compaction) - set(DEFAULT_HISTORY_COMPACTION)
    if unknown_compaction:
        raise ValueError(
            "history_compaction contains unknown fields: "
            + ", ".join(sorted(unknown_compaction))
        )
    history_compaction = dict(DEFAULT_HISTORY_COMPACTION)
    history_compaction.update(raw_compaction)
    if not isinstance(history_compaction["enabled"], bool):
        raise ValueError("history_compaction.enabled must be boolean")
    for field_name in ("trigger_chars", "target_chars", "preserve_recent_turns"):
        value = history_compaction[field_name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"history_compaction.{field_name} must be a positive integer")
    if history_compaction["target_chars"] > history_compaction["trigger_chars"]:
        raise ValueError("history_compaction.target_chars cannot exceed trigger_chars")
    if history_compaction["mode"] not in {"llm", "deterministic"}:
        raise ValueError("history_compaction.mode must be llm or deterministic")
    if history_compaction["fallback"] not in {"deterministic", "error"}:
        raise ValueError("history_compaction.fallback must be deterministic or error")
    payload["history_compaction"] = history_compaction
    execution_assets = payload.get("execution_assets", {})
    if execution_assets is None:
        execution_assets = {}
    if not isinstance(execution_assets, dict):
        raise ValueError("execution_assets must be an object")
    payload["execution_assets"] = deepcopy(execution_assets)
    asset_fingerprints = payload.get("asset_fingerprints", {})
    if asset_fingerprints is None:
        asset_fingerprints = {}
    if not isinstance(asset_fingerprints, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in asset_fingerprints.items()
    ):
        raise ValueError("asset_fingerprints must be an object of string SHA256 values")
    payload["asset_fingerprints"] = deepcopy(asset_fingerprints)
    payload.setdefault("enable_agent_state", True)
    payload.setdefault("enable_checkpoint", False)
    payload.setdefault("resume_from_checkpoint", None)
    payload.setdefault("resume_episode_id", None)
    payload.setdefault("episode_task_id", None)
    payload.setdefault("display_user_input", None)
    if payload["episode_task_id"] is not None and not isinstance(payload["episode_task_id"], str):
        raise ValueError("episode_task_id must be null or a string")
    if payload["display_user_input"] is not None and not isinstance(payload["display_user_input"], str):
        raise ValueError("display_user_input must be null or a string")
    if payload["resume_episode_id"] is not None and not isinstance(payload["resume_episode_id"], str):
        raise ValueError("resume_episode_id must be null or a string")
    for field_name in ("enable_agent_state", "enable_checkpoint"):
        if not isinstance(payload[field_name], bool):
            raise ValueError(f"{field_name} must be boolean")
    if payload["resume_from_checkpoint"] is not None and not isinstance(payload["resume_from_checkpoint"], str):
        raise ValueError("resume_from_checkpoint must be null or a string path")
    retry_policy = dict(DEFAULT_RETRY_POLICY)
    raw_retry_policy = payload.get("retry_policy", {})
    if raw_retry_policy is None:
        raw_retry_policy = {}
    if not isinstance(raw_retry_policy, dict):
        raise ValueError("retry_policy must be an object")
    payload["_legacy_max_attempts_explicit"] = "max_attempts_per_tool" in raw_retry_policy
    retry_policy.update({key: raw_retry_policy[key] for key in DEFAULT_RETRY_POLICY if key in raw_retry_policy})
    if (
        not isinstance(retry_policy["max_attempts_per_tool"], int)
        or isinstance(retry_policy["max_attempts_per_tool"], bool)
        or retry_policy["max_attempts_per_tool"] < 1
    ):
        raise ValueError("retry_policy.max_attempts_per_tool must be a positive integer")
    for field_name in ("replan_on_tool_error", "degrade_on_failure"):
        if not isinstance(retry_policy[field_name], bool):
            raise ValueError(f"retry_policy.{field_name} must be boolean")
    payload["retry_policy"] = retry_policy
    raw_ablation = payload.get("ablation", {})
    if raw_ablation is None:
        raw_ablation = {}
    if not isinstance(raw_ablation, dict):
        raise ValueError("ablation must be an object")
    ablation = dict(DEFAULT_ABLATION)
    if "tool_retry" not in raw_ablation and "retry_replan" in raw_ablation:
        ablation["tool_retry"] = raw_ablation["retry_replan"]
    if "replan" not in raw_ablation and "retry_replan" in raw_ablation:
        ablation["replan"] = raw_ablation["retry_replan"]
    ablation.update({key: raw_ablation[key] for key in DEFAULT_ABLATION if key in raw_ablation})
    for field_name, value in ablation.items():
        if not isinstance(value, bool):
            raise ValueError(f"ablation.{field_name} must be boolean")
    payload["ablation"] = ablation
    raw_tool_execution = payload.get("tool_execution", {})
    if raw_tool_execution is None:
        raw_tool_execution = {}
    if not isinstance(raw_tool_execution, dict):
        raise ValueError("tool_execution must be an object")
    unknown_tool_execution = set(raw_tool_execution) - {
        "schema_mode",
        "enable_cache",
        "enable_retry",
        "max_attempts",
    }
    if unknown_tool_execution:
        raise ValueError(
            f"tool_execution contains unknown fields: {', '.join(sorted(unknown_tool_execution))}"
        )
    tool_execution = {
        "schema_mode": raw_tool_execution.get("schema_mode"),
        "enable_cache": raw_tool_execution.get("enable_cache"),
        "enable_retry": raw_tool_execution.get("enable_retry"),
        "max_attempts": raw_tool_execution.get("max_attempts"),
    }
    if tool_execution["schema_mode"] not in {None, "manual", "auto"}:
        raise ValueError("tool_execution.schema_mode must be manual, auto, or null")
    for field_name in ("enable_cache", "enable_retry"):
        if tool_execution[field_name] is not None and not isinstance(
            tool_execution[field_name], bool
        ):
            raise ValueError(f"tool_execution.{field_name} must be boolean or null")
    max_attempts = tool_execution["max_attempts"]
    if max_attempts is not None and (
        not isinstance(max_attempts, int)
        or isinstance(max_attempts, bool)
        or not 1 <= max_attempts <= 5
    ):
        raise ValueError("tool_execution.max_attempts must be between 1 and 5 or null")
    if not ablation["tool_context"] and tool_execution["enable_cache"] is True:
        raise ValueError(
            "tool_execution.enable_cache=true conflicts with ablation.tool_context=false"
        )
    payload["tool_execution"] = tool_execution
    if execution_mode == "fixture":
        fixtures = payload.get("fixtures")
        if not isinstance(fixtures, dict):
            raise ValueError("fixture mode requires a fixtures object")
        required_fixtures = [
            "selected_memory_path",
            "tools_schema_path",
            "ai_messages_path",
            "tool_messages_path",
        ]
        missing_fixtures = [field for field in required_fixtures if not isinstance(fixtures.get(field), str)]
        if missing_fixtures:
            raise ValueError(f"fixtures missing paths: {', '.join(missing_fixtures)}")
        if payload["save_memory"] != "none":
            raise ValueError("fixture mode requires save_memory=none")
    else:
        selected_ids = payload.setdefault("selected_memory_ids", [])
        if not isinstance(selected_ids, list) or not all(isinstance(item, str) for item in selected_ids):
            raise ValueError("selected_memory_ids must be a list of strings")
        payload.setdefault("use_global_memory", False)
        if not isinstance(payload["use_global_memory"], bool):
            raise ValueError("use_global_memory must be boolean")
    return payload


def _resolve_tool_execution(runtime: dict, tools_file: Path) -> dict[str, Any]:
    config = read_yaml(tools_file)
    if not isinstance(config, dict):
        raise ValueError("tools configuration must be an object")
    settings = config.get("settings", {})
    features = settings.get("features", {}) if isinstance(settings, dict) else {}
    retry_settings = settings.get("retry", {}) if isinstance(settings, dict) else {}
    cache_settings = settings.get("cache", {}) if isinstance(settings, dict) else {}
    if not all(isinstance(item, dict) for item in (settings, features, retry_settings, cache_settings)):
        raise ValueError("tools settings features/cache/retry must be objects")

    requested = deepcopy(runtime["tool_execution"])
    sources: dict[str, str] = {}
    suppressed_by: dict[str, str] = {}
    schema_mode = requested["schema_mode"]
    if schema_mode is None:
        schema_mode = config.get("schema_mode", "manual")
        sources["schema_mode"] = "tools.yaml"
    else:
        sources["schema_mode"] = "tool_execution"

    cache_enabled = requested["enable_cache"]
    if cache_enabled is None:
        cache_enabled = features.get("cache", False)
        sources["enable_cache"] = "tools.yaml"
    else:
        sources["enable_cache"] = "tool_execution"
    if not runtime["ablation"]["tool_context"]:
        cache_enabled = False
        suppressed_by["enable_cache"] = "ablation.tool_context=false"
    elif not runtime["ablation"]["tool_cache"]:
        cache_enabled = False
        suppressed_by["enable_cache"] = "ablation.tool_cache=false"

    retry_enabled = requested["enable_retry"]
    if retry_enabled is None:
        retry_enabled = features.get("retry", False)
        sources["enable_retry"] = "tools.yaml"
    else:
        sources["enable_retry"] = "tool_execution"
    if not runtime["ablation"]["tool_retry"]:
        retry_enabled = False
        suppressed_by["enable_retry"] = "ablation.tool_retry=false"

    max_attempts = requested["max_attempts"]
    warnings: list[str] = []
    if max_attempts is not None:
        sources["max_attempts"] = "tool_execution"
    elif runtime.get("_legacy_max_attempts_explicit"):
        max_attempts = runtime["retry_policy"]["max_attempts_per_tool"]
        sources["max_attempts"] = "legacy_retry_policy"
        warnings.append(
            "retry_policy.max_attempts_per_tool is migrated to B3 execution-level retry; "
            "it only applies to idempotent tools and retryable execution errors"
        )
    else:
        max_attempts = retry_settings.get("max_attempts", 2)
        sources["max_attempts"] = "tools.yaml"
    if (
        not isinstance(max_attempts, int)
        or isinstance(max_attempts, bool)
        or not 1 <= max_attempts <= 5
    ):
        raise ValueError("effective tool max_attempts must be an integer between 1 and 5")

    return {
        "requested": requested,
        "effective": {
            "schema_mode": schema_mode,
            "enable_cache": bool(cache_enabled),
            "enable_retry": bool(retry_enabled),
            "max_attempts": max_attempts,
            "persistent_context": runtime["ablation"]["tool_context"],
        },
        "source": sources,
        "suppressed_by": suppressed_by,
        "warnings": warnings,
        "context": {
            "cache_max_entries": cache_settings.get("max_entries", 128),
            "cache_ttl_seconds": cache_settings.get("ttl_seconds", 300),
            "snapshot_max_entry_bytes": cache_settings.get(
                "snapshot_max_entry_bytes", 256_000
            ),
            "snapshot_max_total_bytes": cache_settings.get(
                "snapshot_max_total_bytes", 2_000_000
            ),
        },
    }


def _build_batch_id(conversation_id: str, llm_call_index: int, tool_calls: list[dict]) -> str:
    payload = json.dumps(
        {
            "conversation_id": conversation_id,
            "llm_call_index": llm_call_index,
            "tool_calls": tool_calls,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return f"batch_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"



def _episode_plan_from_turns(turns: list[dict], state: AgentState | None) -> dict | None:
    if state is not None and isinstance(state.active_plan, dict) and state.active_plan:
        return deepcopy(state.active_plan)
    for turn in reversed(turns):
        ai_message = turn.get("ai_message") if isinstance(turn, dict) else None
        if isinstance(ai_message, dict) and isinstance(ai_message.get("plan"), dict):
            return deepcopy(ai_message["plan"])
    return None


def _episode_actions_from_turns(turns: list[dict], terminal_error: dict | None = None) -> list[dict]:
    actions: list[dict] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        ai_message = turn.get("ai_message") if isinstance(turn.get("ai_message"), dict) else {}
        for call in ai_message.get("tool_calls", []) or []:
            if isinstance(call, dict):
                actions.append({
                    "type": "tool_call",
                    "turn_index": turn.get("turn_index"),
                    "user_turn_id": turn.get("user_turn_id"),
                    "tool_call_id": call.get("id"),
                    "name": call.get("name"),
                    "args": deepcopy(call.get("args", {})),
                    "status": "requested",
                })
        if ai_message.get("content"):
            actions.append({
                "type": "assistant_answer",
                "turn_index": turn.get("turn_index"),
                "user_turn_id": turn.get("user_turn_id"),
                "content": ai_message.get("content"),
                "status": turn.get("llm_status", "success"),
            })
        for message in turn.get("tool_messages", []) or []:
            if isinstance(message, dict):
                actions.append({
                    "type": "tool_result",
                    "turn_index": turn.get("turn_index"),
                    "user_turn_id": turn.get("user_turn_id"),
                    "tool_call_id": message.get("tool_call_id"),
                    "name": message.get("name"),
                    "status": message.get("status", "unknown"),
                    "content": message.get("content"),
                })
    if isinstance(terminal_error, dict):
        for call in terminal_error.get("unexecuted_tool_calls", []) or []:
            if isinstance(call, dict):
                actions.append({
                    "type": "tool_call",
                    "tool_call_id": call.get("id"),
                    "name": call.get("name"),
                    "args": deepcopy(call.get("args", {})),
                    "status": "unexecuted",
                    "reason": terminal_error.get("message"),
                })
    return actions


def _episode_task_desc(runtime: dict, status: str, final_answer: str, warnings: list[str], selected_memory: dict | None) -> dict:
    return {
        "conversation_id": runtime["conversation_id"],
        "user_input": runtime.get("user_input"),
        "display_user_input": runtime.get("display_user_input"),
        "episode_task_id": runtime.get("episode_task_id"),
        "conversation_turns": deepcopy(runtime.get("conversation_turns", [])),
        "execution_mode": runtime.get("execution_mode"),
        "toolset": runtime.get("toolset"),
        "status": status,
        "final_answer": final_answer,
        "warnings": list(warnings),
        "selected_memory_summary": _summarize_memory(selected_memory or {}),
    }


def _episode_results(status: str, final_answer: str, user_turn_results: list[dict], trace: dict, terminal_error: dict | None) -> dict:
    return {
        "status": status,
        "final_answer": final_answer,
        "user_turn_results": deepcopy(user_turn_results),
        "llm_call_count": trace.get("llm_call_count"),
        "tool_rounds_used": trace.get("tool_rounds_used"),
        "completed_user_turn_ids": deepcopy(trace.get("completed_user_turn_ids", [])),
        "error": deepcopy(terminal_error),
    }


def _episode_memory_doc(memory_file: Path, episode_id: str) -> dict | None:
    try:
        from b5_memory import EpisodeStore, _memory_paths

        episode = EpisodeStore(_memory_paths(str(memory_file))["episodes"]).load_episode(episode_id)
    except Exception:
        return None
    if not isinstance(episode, dict) or not episode:
        return None
    content = json.dumps(
        {
            "episode_id": episode_id,
            "meta": episode.get("meta"),
            "task": episode.get("task"),
            "plan": episode.get("plan"),
            "actions": episode.get("actions"),
            "results": episode.get("results"),
        },
        ensure_ascii=False,
        default=str,
    )
    return {
        "memory_id": episode_id,
        "memory_type": "episode",
        "content": content,
        "source": "resume_episode_id",
    }


def _resume_episode_instruction(selected_memory: dict) -> str:
    episode_docs = [
        doc
        for doc in selected_memory.get("selected_memory_docs", [])
        if doc.get("memory_type") == "episode" and doc.get("source") == "resume_episode_id"
    ]
    if not episode_docs:
        return ""
    try:
        episode = json.loads(episode_docs[-1].get("content", "{}"))
    except Exception:
        return ""
    task = episode.get("task") if isinstance(episode.get("task"), dict) else {}
    plan = episode.get("plan") if isinstance(episode.get("plan"), dict) else {}
    actions = episode.get("actions") if isinstance(episode.get("actions"), list) else []
    original_task = task.get("user_input") or plan.get("goal") or ""
    pending_steps = [
        step
        for step in plan.get("steps", [])
        if isinstance(step, dict)
        and step.get("status") not in {"success", "completed", "done", "skipped"}
    ]
    unexecuted_actions = [
        action
        for action in actions
        if isinstance(action, dict)
        and action.get("type") == "tool_call"
        and action.get("status") in {"requested", "pending", "unexecuted"}
    ]
    if not original_task and not pending_steps and not unexecuted_actions:
        return ""
    payload = {
        "resume_episode_id": episode_docs[-1].get("memory_id"),
        "original_task": original_task,
        "pending_plan_steps": pending_steps,
        "pending_tool_calls": unexecuted_actions,
    }
    return (
        "Resume the unfinished episode below. Continue the original task, execute "
        "the pending tool calls or pending plan steps before producing the final "
        "answer, and do not answer from memory alone.\n"
        + json.dumps(payload, ensure_ascii=False, default=str)
    )


def _memory_context(selected_memory: dict) -> str:
    sections = []
    for document in selected_memory.get("selected_memory_docs", []):
        sections.append(
            f'<memory id="{document["memory_id"]}" type="{document["memory_type"]}">\n'
            f'{document["content"].strip()}\n</memory>'
        )
    return "\n\n".join(sections)


def _current_turn_tool_state(messages: list[dict]) -> dict:
    """Summarize ToolMessages produced after the latest user message."""
    latest_user_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if messages[index].get("role") == "user"
        ),
        -1,
    )
    tool_messages = [
        message
        for message in messages[latest_user_index + 1 :]
        if message.get("role") == "tool"
    ]
    successful = [message for message in tool_messages if message.get("status") == "success"]
    failed = [message for message in tool_messages if message.get("status") != "success"]
    if successful and failed:
        phase = "tool_mixed"
    elif successful:
        phase = "tool_success"
    elif failed:
        phase = "tool_error"
    else:
        phase = "planning"
    return {
        "phase": phase,
        "tool_call_ids": [message.get("tool_call_id") for message in tool_messages],
        "successful_tool_call_ids": [
            message.get("tool_call_id") for message in successful
        ],
        "failed_tool_call_ids": [message.get("tool_call_id") for message in failed],
    }


def _system_prompt_for_model_call(
    base_task_prompt: str,
    memory_context: str,
    mode: str,
    tool_state: dict,
) -> tuple[str, dict]:
    """Build the system prompt for one B4 call without mutating persisted messages."""
    phase = tool_state.get("phase", "planning")
    if mode == "legacy":
        prompt = _compose_system_prompt(base_task_prompt, memory_context)
        injected = bool(memory_context.strip())
        suppressed_reason = None
    elif phase == "tool_success":
        prompt = _compose_system_prompt(base_task_prompt, TOOL_SUCCESS_MEMORY_RULE)
        injected = False
        suppressed_reason = (
            "memory_injection_mode_off"
            if mode == "off"
            else "successful_tool_result_is_authoritative"
        )
    elif phase == "tool_error":
        prompt = _compose_system_prompt(base_task_prompt, TOOL_ERROR_MEMORY_RULE)
        injected = False
        suppressed_reason = "tool_error_must_not_be_replaced_by_memory"
    elif phase == "tool_mixed":
        prompt = _compose_system_prompt(base_task_prompt, TOOL_MIXED_MEMORY_RULE)
        injected = False
        suppressed_reason = (
            "memory_injection_mode_off"
            if mode == "off"
            else "current_tool_results_are_authoritative"
        )
    elif mode == "off":
        prompt = base_task_prompt.strip()
        injected = False
        suppressed_reason = "memory_injection_mode_off"
    else:
        prompt = _compose_system_prompt(base_task_prompt, memory_context)
        injected = bool(memory_context.strip())
        suppressed_reason = None
    return prompt, {
        "mode": mode,
        "phase": phase,
        "memory_injected": injected,
        "suppressed_reason": suppressed_reason,
        **deepcopy(tool_state),
    }


def _default_llm_mode(model_config: Path) -> str:
    config = read_yaml(model_config)
    return config.get("runtime", {}).get("default_mode", "mock")


def generate_ai_message(*args, **kwargs) -> dict:
    """Lazy B4 proxy retained as the integrated-mode injection point."""
    from b4_local_agent_llm import generate_ai_message as b4_generate_ai_message

    return b4_generate_ai_message(*args, **kwargs)


def _load_fixture_dialogue(input_file: Path, runtime: dict) -> dict:
    fixtures = runtime["fixtures"]
    ai_messages = read_json(resolve_from_file(fixtures["ai_messages_path"], input_file))
    tool_messages = read_json(resolve_from_file(fixtures["tool_messages_path"], input_file))
    if not isinstance(ai_messages, list) or not ai_messages:
        raise ValueError("preset AI messages must be a non-empty JSON array")
    if not isinstance(tool_messages, dict):
        raise ValueError("preset ToolMessages must be an object keyed by tool_call_id")
    for message in ai_messages:
        validate_ai_message(message)
    return {"ai_messages": ai_messages, "tool_messages": tool_messages}


def _load_fixture_inputs(input_file: Path, runtime: dict) -> dict:
    fixtures = runtime["fixtures"]
    selected_memory = read_json(resolve_from_file(fixtures["selected_memory_path"], input_file))
    tools_schema = read_json(resolve_from_file(fixtures["tools_schema_path"], input_file))
    dialogue = _load_fixture_dialogue(input_file, runtime)
    if not isinstance(selected_memory, dict):
        raise ValueError("preset memory must be a JSON object")
    if not isinstance(tools_schema, list):
        raise ValueError("preset tools_schema must be a JSON array")
    return {
        "selected_memory": selected_memory,
        "tools_schema": tools_schema,
        "ai_messages": dialogue["ai_messages"],
        "tool_messages": dialogue["tool_messages"],
    }


def _fixture_tool_messages(tool_calls: list[dict], preset_messages: dict) -> list[dict]:
    results = []
    for call in tool_calls:
        call_id = call.get("id")
        message = deepcopy(preset_messages.get(call_id))
        if not isinstance(message, dict):
            raise ValueError(f"fixture ToolMessage does not exist for tool_call_id: {call_id}")
        if message.get("role") != "tool" or message.get("tool_call_id") != call_id:
            raise ValueError(f"invalid fixture ToolMessage for tool_call_id: {call_id}")
        if message.get("name") != call.get("name"):
            raise ValueError(f"fixture ToolMessage name does not match call: {call_id}")
        results.append(message)
    return results


def run_agent(
    input_path: str,
    tools_config: str | None,
    memory_config: str | None,
    model_config: str | None,
    outdir: str,
    llm_mode: str | None = None,
) -> dict:
    started = perf_counter()
    input_file = Path(input_path).resolve()
    output_dir = Path(outdir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = _validate_runtime_input(read_json(input_file))
    runtime["_checkpoint_identity"] = _runtime_checkpoint_identity(runtime, input_file)
    print(f"user_input: {runtime.get('display_user_input') or runtime['user_input']}")
    execution_mode = runtime["execution_mode"]
    agent_state_enabled = _is_enabled(runtime, "enable_agent_state", "agent_state")
    checkpoint_enabled = _is_enabled(runtime, "enable_checkpoint", "checkpoint")
    if runtime.get("resume_from_checkpoint") and not runtime["ablation"]["checkpoint"]:
        raise ValueError("resume_from_checkpoint cannot be used when ablation.checkpoint=false")
    resume_payload = _load_resume_checkpoint(input_file, runtime)
    state_history = deepcopy(resume_payload.get("state_history", [])) if resume_payload else []
    checkpoints = deepcopy(resume_payload.get("checkpoints", [])) if resume_payload else []
    module_calls = deepcopy(resume_payload.get("module_calls", [])) if resume_payload else []
    recovery = {
        "diagnostics": [],
        "tool_retry_counts": {},
        "llm_retry_count": 0,
        "replan_triggered": False,
        "degraded": False,
        "degrade_reason": None,
    }
    if resume_payload and isinstance(resume_payload.get("recovery"), dict):
        recovery.update(deepcopy(resume_payload["recovery"]))
    if resume_payload:
        module_calls.append(
            {
                "timestamp": now_iso(),
                "module": "B1",
                "action": "resume_checkpoint",
                "input": {"path": resume_payload["_checkpoint_path"]},
                "status": "success",
                "latency_ms": 0.0,
                "output": {"recent_phase": resume_payload.get("recent_phase")},
            }
        )
    state = _restore_state(resume_payload, runtime) if resume_payload else None
    if agent_state_enabled:
        if resume_payload:
            _transition(state, state_history, state.phase, f"resumed from {resume_payload['_checkpoint_path']}")
        else:
            state = AgentState(
                phase="NEW",
                conversation_id=runtime["conversation_id"],
                execution_mode=execution_mode,
                toolset=runtime["toolset"],
                max_turns=runtime["max_turns"],
            )
            _transition(state, state_history, "INIT", "runtime input validated", started=started)
    prompt_path = resolve_from_file(runtime["system_prompt_path"], input_file)
    system_prompt = read_text(prompt_path).strip()
    fixture_data = None
    tools_file = memory_file = model_file = None
    execute_tool_calls_func = None
    tool_execution_context = None
    tool_execution_config = None
    context_restore_warnings: list[str] = []
    selected_memory = deepcopy(resume_payload.get("selected_memory_data")) if resume_payload else None
    tools_schema = deepcopy(resume_payload.get("tools_schema")) if resume_payload else None
    schema_path = None
    if execution_mode == "fixture":
        if resume_payload:
            fixture_data = _load_fixture_dialogue(input_file, runtime)
            if selected_memory is None or tools_schema is None:
                fixture_data = _load_fixture_inputs(input_file, runtime)
                selected_memory = fixture_data["selected_memory"]
                tools_schema = fixture_data["tools_schema"]
        else:
            load_started = perf_counter()
            _transition(state, state_history, "LOAD_MEMORY", "load fixture memory", started=load_started)
            fixture_data = _load_fixture_inputs(input_file, runtime)
            selected_memory = fixture_data["selected_memory"]
            _record_module_call(
                module_calls,
                "fixture",
                "load_memory",
                {"path": runtime["fixtures"]["selected_memory_path"]},
                "success",
                load_started,
                _summarize_memory(selected_memory),
            )
            _sync_state(state, [], selected_memory, None, 0, 0, [], [], None, "")
            _write_checkpoint(
                state,
                runtime,
                output_dir,
                [],
                [],
                selected_memory,
                None,
                state_history,
                checkpoints,
                module_calls,
                recovery,
                checkpoint_enabled,
            )
            schema_started = perf_counter()
            _transition(state, state_history, "LOAD_TOOLS", "load fixture tools schema", started=schema_started)
            tools_schema = fixture_data["tools_schema"]
            _record_module_call(
                module_calls,
                "fixture",
                "load_tools_schema",
                {"path": runtime["fixtures"]["tools_schema_path"]},
                "success",
                schema_started,
                _summarize_tools_schema(tools_schema, runtime["fixtures"]["tools_schema_path"]),
            )
            schema_path = runtime["fixtures"]["tools_schema_path"]
            _sync_state(state, [], selected_memory, tools_schema, 0, 0, [], [], None, "", schema_path)
            _write_checkpoint(
                state,
                runtime,
                output_dir,
                [],
                [],
                selected_memory,
                tools_schema,
                state_history,
                checkpoints,
                module_calls,
                recovery,
                checkpoint_enabled,
            )
        mode = "fixture"
        schema_path = runtime["fixtures"]["tools_schema_path"]
    else:
        if not tools_config or not memory_config or not model_config:
            raise ValueError("integrated mode requires tools_config, memory_config, and model_config")
        from b3.context import ToolExecutionContext
        from b3_tool_layer import (
            execute_tool_calls,
            get_execution_context_identity,
            get_tools_schema,
        )
        from b5_memory import load_memory

        execute_tool_calls_func = execute_tool_calls
        tools_file = Path(tools_config).resolve()
        memory_file = Path(memory_config).resolve()
        model_file = Path(model_config).resolve()
        tool_execution_config = _resolve_tool_execution(runtime, tools_file)
        context_config = tool_execution_config["context"]
        if tool_execution_config["effective"]["persistent_context"]:
            expected_identity = get_execution_context_identity(
                str(tools_file),
                runtime["conversation_id"],
                runtime["toolset"],
                schema_mode=tool_execution_config["effective"]["schema_mode"],
            )
            context_snapshot = (
                resume_payload.get("tool_execution_context") if resume_payload else None
            )
            if context_snapshot is not None:
                tool_execution_context = ToolExecutionContext.restore(
                    context_snapshot,
                    expected_identity=expected_identity,
                )
                if state is not None:
                    state.context_restored = True
            else:
                tool_execution_context = ToolExecutionContext(
                    runtime["conversation_id"],
                    cache_max_entries=context_config["cache_max_entries"],
                    cache_ttl_seconds=context_config["cache_ttl_seconds"],
                )
                if resume_payload:
                    context_restore_warnings.append(
                        "checkpoint has no restorable B3 context; resumed with an empty context"
                    )
            tool_execution_context.bind_identity(
                toolset=expected_identity["toolset"],
                schema_mode=expected_identity["schema_mode"],
                config_fingerprint=expected_identity["config_fingerprint"],
                tool_versions=expected_identity["tool_versions"],
            )
        runtime["_tool_execution_context"] = tool_execution_context
        runtime["_resolved_tool_execution"] = tool_execution_config
        runtime["_tool_batch_state"] = (
            deepcopy(resume_payload.get("tool_batch_state")) if resume_payload else None
        )
        if selected_memory is None:
            load_started = perf_counter()
            _transition(state, state_history, "LOAD_MEMORY", "call B5 load_memory", started=load_started)
            try:
                selected_memory = load_memory(
                    str(memory_file),
                    runtime["selected_memory_ids"],
                    runtime["use_global_memory"],
                    runtime["user_input"],
                    str(output_dir),
                )
            except Exception as exc:
                _record_module_call(
                    module_calls,
                    "B5",
                    "load_memory",
                    {
                        "memory_config": str(memory_file),
                        "selected_memory_ids": runtime["selected_memory_ids"],
                        "use_global_memory": runtime["use_global_memory"],
                    },
                    "error",
                    load_started,
                    error=_error_payload(exc),
                )
                raise
            _record_module_call(
                module_calls,
                "B5",
                "load_memory",
                {
                    "memory_config": str(memory_file),
                    "selected_memory_ids": runtime["selected_memory_ids"],
                    "use_global_memory": runtime["use_global_memory"],
                },
                selected_memory.get("status", "success") if isinstance(selected_memory, dict) else "success",
                load_started,
                _summarize_memory(selected_memory),
                "selected_memory.json",
            )
            resume_episode_id = runtime.get("resume_episode_id")
            if resume_episode_id:
                episode_doc = _episode_memory_doc(memory_file, resume_episode_id)
                if episode_doc is not None:
                    selected_memory.setdefault("selected_memory_docs", []).append(episode_doc)
                    selected_memory["selected_count"] = len(selected_memory.get("selected_memory_docs", []))
                    selected_memory["episode_context_id"] = resume_episode_id
                    write_json(selected_memory, output_dir / "selected_memory.json")
                    _record_module_call(
                        module_calls,
                        "B5",
                        "load_episode_context",
                        {"memory_config": str(memory_file), "episode_id": resume_episode_id},
                        "success",
                        load_started,
                        {"episode_id": resume_episode_id},
                        "selected_memory.json",
                    )
                else:
                    warnings.append(f"resume episode not found: {resume_episode_id}")
            _sync_state(state, [], selected_memory, None, 0, 0, [], [], None, "")
            _write_checkpoint(
                state,
                runtime,
                output_dir,
                [],
                [],
                selected_memory,
                None,
                state_history,
                checkpoints,
                module_calls,
                recovery,
                checkpoint_enabled,
            )
        if tools_schema is None:
            schema_started = perf_counter()
            _transition(state, state_history, "LOAD_TOOLS", "call B3 get_tools_schema", started=schema_started)
            try:
                tools_schema = get_tools_schema(
                    str(tools_file),
                    runtime["toolset"],
                    str(output_dir),
                    schema_mode=tool_execution_config["effective"]["schema_mode"],
                )
            except Exception as exc:
                _record_module_call(
                    module_calls,
                    "B3",
                    "get_tools_schema",
                    {
                        "tools_config": str(tools_file),
                        "toolset": runtime["toolset"],
                        "schema_mode": tool_execution_config["effective"]["schema_mode"],
                    },
                    "error",
                    schema_started,
                    error=_error_payload(exc),
                )
                raise
            _record_module_call(
                module_calls,
                "B3",
                "get_tools_schema",
                {
                    "tools_config": str(tools_file),
                    "toolset": runtime["toolset"],
                    "schema_mode": tool_execution_config["effective"]["schema_mode"],
                },
                "success",
                schema_started,
                _summarize_tools_schema(tools_schema, "tools_schema.json"),
                "tools_schema.json",
            )
            _sync_state(state, [], selected_memory, tools_schema, 0, 0, [], [], None, "", "tools_schema.json")
            _write_checkpoint(
                state,
                runtime,
                output_dir,
                [],
                [],
                selected_memory,
                tools_schema,
                state_history,
                checkpoints,
                module_calls,
                recovery,
                checkpoint_enabled,
            )
        mode = llm_mode or _default_llm_mode(model_file)
        schema_path = "tools_schema.json"
    resume_counters = resume_payload.get("counters", {}) if resume_payload else {}
    messages = deepcopy(resume_payload.get("messages", [])) if resume_payload else []
    turns = deepcopy(resume_payload.get("turns", [])) if resume_payload else []
    conversation_turns = runtime["conversation_turns"]
    current_user_turn_index = state.current_user_turn_index if state else 0
    stored_user_turn_index = current_user_turn_index
    resume_after_completed_turn = bool(
        resume_payload
        and state
        and state.phase == "USER_TURN_COMPLETED"
        and conversation_turns[current_user_turn_index]["turn_id"]
        in state.completed_user_turn_ids
    )
    resume_completed_final_turn = bool(
        resume_after_completed_turn
        and current_user_turn_index + 1 >= len(conversation_turns)
    )
    if resume_after_completed_turn and not resume_completed_final_turn:
        current_user_turn_index += 1
    if not 0 <= current_user_turn_index < len(conversation_turns):
        raise ValueError("checkpoint current_user_turn_index is outside conversation_turns")
    current_user_turn = conversation_turns[current_user_turn_index]
    memory_context = _memory_context(selected_memory or {})
    resume_episode_instruction = _resume_episode_instruction(selected_memory or {})
    current_user_content = current_user_turn["content"]
    if resume_episode_instruction:
        current_user_content = current_user_content + "\n\n" + resume_episode_instruction
    base_task_prompt = system_prompt
    active_task_prompt = _replay_task_prompt(
        conversation_turns,
        current_user_turn_index,
        input_file,
        base_task_prompt,
        runtime["ablation"]["prompt_dynamic"],
    )
    prompt_history = deepcopy(state.prompt_history) if state else []
    prompt_state = deepcopy(state.prompt_state) if state else {}
    if not messages:
        prompt_history = []
        active_task_prompt, system_prompt, prompt_state = _apply_prompt_action(
            _effective_prompt_action(runtime, current_user_turn_index, current_user_turn["prompt_action"]),
            input_file,
            base_task_prompt,
            base_task_prompt,
            memory_context,
            current_user_turn["turn_id"],
            prompt_history,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": current_user_content,
                "user_turn_id": current_user_turn["turn_id"],
            },
        ]
    else:
        if resume_after_completed_turn and not resume_completed_final_turn:
            previous_task_prompt = _replay_task_prompt(
                conversation_turns,
                stored_user_turn_index,
                input_file,
                base_task_prompt,
                runtime["ablation"]["prompt_dynamic"],
            )
            active_task_prompt, system_prompt, prompt_state = _apply_prompt_action(
                _effective_prompt_action(runtime, current_user_turn_index, current_user_turn["prompt_action"]),
                input_file,
                base_task_prompt,
                previous_task_prompt,
                memory_context,
                current_user_turn["turn_id"],
                prompt_history,
            )
            messages[0] = {"role": "system", "content": system_prompt}
            messages.append(
                {
                    "role": "user",
                    "content": current_user_content,
                    "user_turn_id": current_user_turn["turn_id"],
                }
            )
        else:
            system_prompt = _compose_system_prompt(active_task_prompt, memory_context)
        if not prompt_state:
            prompt_state = {
                "version": len(prompt_history) or 1,
                "effective_turn_id": current_user_turn["turn_id"],
                "operation": "resume",
                "variant": None,
                "source": "checkpoint",
                "task_prompt_sha256": _sha256_text(active_task_prompt),
                "memory_context_sha256": _sha256_text(memory_context),
                "system_prompt_sha256": _sha256_text(system_prompt),
            }
        if messages[0].get("role") != "system":
            raise ValueError("checkpoint messages must start with a system message")
        if resume_payload and resume_payload.get("checkpoint_format_version") == 3:
            expected_prompt_sha = prompt_state.get("system_prompt_sha256")
            if expected_prompt_sha != _sha256_text(messages[0].get("content", "")):
                raise ValueError("B1 checkpoint v3 identity mismatch: active prompt")
    tool_rounds = int(resume_counters.get("tool_rounds_used", state.tool_rounds_used if state else 0))
    llm_calls = int(resume_counters.get("llm_call_count", state.llm_call_count if state else 0))
    all_tool_messages = [deepcopy(message) for message in messages if message.get("role") == "tool"]
    user_turn_results = deepcopy(state.user_turn_results) if state else []
    completed_user_turn_ids = list(state.completed_user_turn_ids) if state else []
    current_user_tool_rounds = sum(
        1
        for item in turns
        if item.get("tool_messages")
        and item.get("user_turn_index", 0) == current_user_turn_index
    )
    current_turn_llm_start = (
        int(user_turn_results[-1].get("llm_call_end", 0)) if user_turn_results else 0
    )
    current_turn_tool_start = (
        int(user_turn_results[-1].get("tool_call_end") or len(all_tool_messages))
        if user_turn_results
        else 0
    )
    had_user_turn_errors = any(item.get("status") != "success" for item in user_turn_results)
    history_compaction_state = (
        deepcopy(state.history_compaction)
        if state and isinstance(state.history_compaction, dict)
        else {}
    )
    history_compaction_state.setdefault("events", [])
    history_compaction_state.setdefault("summary_llm_call_count", 0)
    history_compaction_state["configured"] = deepcopy(runtime["history_compaction"])
    history_compaction_state["effective_enabled"] = bool(
        runtime["history_compaction"]["enabled"]
        and runtime["ablation"]["history_compaction"]
    )
    memory_injection_decisions: list[dict] = []
    last_memory_injection_decision: dict = {}
    final_answer = state.final_answer if state else ""
    status = "success"
    terminal_error = deepcopy(state.error) if state else None
    warnings = list(state.warnings) if state else []
    if resume_payload and resume_payload.get("checkpoint_format_version", 1) < 3:
        warning = (
            f"resumed legacy B1 checkpoint v{resume_payload.get('checkpoint_format_version', 1)}; "
            "prompt and history identity checks are unavailable"
        )
        if warning not in warnings:
            warnings.append(warning)
    if tool_execution_config:
        for warning in tool_execution_config["warnings"]:
            if warning not in warnings:
                warnings.append(warning)
    for warning in context_restore_warnings:
        if warning not in warnings:
            warnings.append(warning)
    memory_warning = "memory selection completed with errors"
    if isinstance(selected_memory, dict) and selected_memory.get("status") in {"partial", "error"} and memory_warning not in warnings:
        warnings.append(memory_warning)
    if state is not None:
        state.current_user_turn_index = current_user_turn_index
        state.current_user_turn_id = current_user_turn["turn_id"]
        state.user_turn_results = deepcopy(user_turn_results)
        state.completed_user_turn_ids = list(completed_user_turn_ids)
        state.prompt_state = deepcopy(prompt_state)
        state.prompt_history = deepcopy(prompt_history)
        state.history_compaction = deepcopy(history_compaction_state)
    resume_terminal = resume_payload and (
        resume_completed_final_turn
        or
        resume_payload.get("recent_phase") in TERMINAL_PHASES or (state and state.phase in TERMINAL_PHASES)
    )
    if resume_terminal:
        if resume_completed_final_turn and user_turn_results:
            status = user_turn_results[-1].get("status", "success")
            final_answer = user_turn_results[-1].get("answer", final_answer)
            terminal_error = deepcopy(user_turn_results[-1].get("error"))
        elif state and state.phase == "DEGRADED_DONE":
            status = "degraded_done"
        elif state and state.phase == "FAILED":
            status = _failure_status((terminal_error or {}).get("type", "failed"))

    resume_tool_batch = deepcopy(runtime.get("_tool_batch_state"))
    if resume_tool_batch is not None:
        if not isinstance(resume_tool_batch, dict) or resume_tool_batch.get("status") not in {
            "pending",
            "running",
            "completed",
        }:
            raise ValueError("checkpoint tool_batch_state is invalid")
        if resume_tool_batch.get("status") == "completed":
            resume_tool_batch = None
            runtime["_tool_batch_state"] = None

    def complete_user_turn(
        turn_status: str,
        answer: str,
        error_payload: dict | None,
    ) -> bool:
        nonlocal current_user_turn_index
        nonlocal current_user_turn
        nonlocal current_user_tool_rounds
        nonlocal current_turn_llm_start
        nonlocal current_turn_tool_start
        nonlocal active_task_prompt
        nonlocal system_prompt
        nonlocal prompt_state
        nonlocal final_answer
        nonlocal status
        nonlocal terminal_error
        nonlocal had_user_turn_errors
        nonlocal resume_tool_batch

        if turn_status != "success":
            had_user_turn_errors = True
            if runtime["on_user_turn_error"] == "degrade_continue" and turn_status != "degraded_done":
                answer = _build_degraded_answer(
                    (error_payload or {}).get("message", "user turn failed"),
                    runtime,
                    selected_memory,
                    messages,
                )
                turn_status = "degraded_done"
        final_answer = answer
        result = {
            "user_turn_index": current_user_turn_index,
            "user_turn_id": current_user_turn["turn_id"],
            "status": turn_status,
            "answer": answer,
            "error": deepcopy(error_payload),
            "llm_call_start": current_turn_llm_start + 1,
            "llm_call_end": llm_calls,
            "llm_call_count": max(0, llm_calls - current_turn_llm_start),
            "tool_call_start": (
                current_turn_tool_start + 1
                if len(all_tool_messages) > current_turn_tool_start
                else None
            ),
            "tool_call_end": (
                len(all_tool_messages)
                if len(all_tool_messages) > current_turn_tool_start
                else None
            ),
            "tool_call_count": max(0, len(all_tool_messages) - current_turn_tool_start),
            "tool_round_count": current_user_tool_rounds,
            "prompt_version": prompt_state.get("version"),
            "prompt_sha256": prompt_state.get("system_prompt_sha256"),
        }
        turn_id = current_user_turn["turn_id"]
        existing_index = next(
            (
                index
                for index, item in enumerate(user_turn_results)
                if item.get("user_turn_id") == turn_id
            ),
            None,
        )
        if existing_index is None:
            user_turn_results.append(result)
        else:
            user_turn_results[existing_index] = result
        if turn_id not in completed_user_turn_ids:
            completed_user_turn_ids.append(turn_id)
        if state is not None:
            state.user_turn_results = deepcopy(user_turn_results)
            state.completed_user_turn_ids = list(completed_user_turn_ids)
        _transition(
            state,
            state_history,
            "USER_TURN_COMPLETED",
            f"user turn {turn_id} completed with status={turn_status}",
            turn_index=llm_calls,
        )
        _sync_state(
            state,
            messages,
            selected_memory,
            tools_schema,
            llm_calls,
            tool_rounds,
            turns,
            warnings,
            error_payload,
            final_answer,
            schema_path,
        )
        _write_checkpoint(
            state,
            runtime,
            output_dir,
            messages,
            turns,
            selected_memory,
            tools_schema,
            state_history,
            checkpoints,
            module_calls,
            recovery,
            checkpoint_enabled,
        )

        has_next_turn = current_user_turn_index + 1 < len(conversation_turns)
        if not has_next_turn:
            return False
        if turn_status != "success" and runtime["on_user_turn_error"] == "stop":
            return False

        current_user_turn_index += 1
        current_user_turn = conversation_turns[current_user_turn_index]
        runtime["user_input"] = current_user_turn["content"]
        active_task_prompt, system_prompt, prompt_state = _apply_prompt_action(
            _effective_prompt_action(runtime, current_user_turn_index, current_user_turn["prompt_action"]),
            input_file,
            base_task_prompt,
            active_task_prompt,
            memory_context,
            current_user_turn["turn_id"],
            prompt_history,
        )
        messages[0] = {"role": "system", "content": system_prompt}
        messages.append(
            {
                "role": "user",
                "content": current_user_turn["content"],
                "user_turn_id": current_user_turn["turn_id"],
            }
        )
        current_user_tool_rounds = 0
        current_turn_llm_start = llm_calls
        current_turn_tool_start = len(all_tool_messages)
        status = "success"
        terminal_error = None
        resume_tool_batch = None
        runtime["_tool_batch_state"] = None
        if state is not None:
            state.current_user_turn_index = current_user_turn_index
            state.current_user_turn_id = current_user_turn["turn_id"]
            state.prompt_state = deepcopy(prompt_state)
            state.prompt_history = deepcopy(prompt_history)
            state.active_plan = {}
            state.step_progress = []
            state.current_step_id = None
        _transition(
            state,
            state_history,
            "USER_TURN_READY",
            f"user turn {current_user_turn['turn_id']} appended",
            turn_index=llm_calls,
        )
        _sync_state(
            state,
            messages,
            selected_memory,
            tools_schema,
            llm_calls,
            tool_rounds,
            turns,
            warnings,
            terminal_error,
            final_answer,
            schema_path,
        )
        _write_checkpoint(
            state,
            runtime,
            output_dir,
            messages,
            turns,
            selected_memory,
            tools_schema,
            state_history,
            checkpoints,
            module_calls,
            recovery,
            checkpoint_enabled,
        )
        return True

    def finalize_model_messages(model_messages: list[dict]) -> list[dict]:
        if not model_messages or model_messages[0].get("role") != "system":
            raise ValueError("model messages must start with a system message")
        tool_state = _current_turn_tool_state(messages)
        model_system_prompt, decision = _system_prompt_for_model_call(
            active_task_prompt,
            memory_context,
            runtime["memory_injection_mode"],
            tool_state,
        )
        model_messages[0] = {**model_messages[0], "content": model_system_prompt}
        format_reminder_injected = False
        if (
            runtime["memory_injection_mode"] != "legacy"
            and decision["phase"] in {"tool_success", "tool_mixed"}
        ):
            for message in reversed(model_messages):
                if message.get("role") == "user":
                    message["content"] = _compose_system_prompt(
                        message.get("content", ""), POST_TOOL_USER_FORMAT_RULE
                    )
                    format_reminder_injected = True
                    break
        loaded_ids = [
            document.get("memory_id")
            for document in (selected_memory or {}).get("selected_memory_docs", [])
            if isinstance(document, dict) and isinstance(document.get("memory_id"), str)
        ]
        decision.update(
            {
                "timestamp": now_iso(),
                "llm_call_index": llm_calls,
                "user_turn_id": current_user_turn["turn_id"],
                "memory_loaded_ids": loaded_ids,
                "memory_context_chars": len(memory_context),
                "model_memory_marker_present": "<memory " in model_system_prompt,
                "model_system_prompt_sha256": _sha256_text(model_system_prompt),
                "post_tool_user_format_reminder": format_reminder_injected,
            }
        )
        memory_injection_decisions.append(deepcopy(decision))
        last_memory_injection_decision.clear()
        last_memory_injection_decision.update(deepcopy(decision))
        append_jsonl(decision, output_dir / "memory_injection_decisions.jsonl")
        history_compaction_state["model_chars"] = _messages_char_count(model_messages)
        if state is not None:
            state.full_message_count = len(messages)
            state.model_message_count = len(model_messages)
            state.history_compaction = deepcopy(history_compaction_state)
        return model_messages

    def build_model_messages() -> list[dict]:
        config = runtime["history_compaction"]
        full_chars = _messages_char_count(messages)
        if not runtime["ablation"]["conversation_history"]:
            latest_user_index = max(
                index for index, message in enumerate(messages) if message.get("role") == "user"
            )
            model_messages = [deepcopy(messages[0])] + deepcopy(messages[latest_user_index:])
            history_compaction_state.update(
                {
                    "effective_enabled": False,
                    "active": False,
                    "source": "stateless_ablation",
                    "full_chars": full_chars,
                    "model_chars": _messages_char_count(model_messages),
                    "covered_message_count": latest_user_index - 1,
                }
            )
            if state is not None:
                state.history_compaction = deepcopy(history_compaction_state)
                state.full_message_count = len(messages)
                state.model_message_count = len(model_messages)
            return finalize_model_messages(model_messages)
        effective_enabled = bool(
            config["enabled"] and runtime["ablation"]["history_compaction"]
        )
        boundary = _compaction_boundary(messages, config["preserve_recent_turns"])
        if not effective_enabled or full_chars <= config["trigger_chars"] or boundary is None:
            model_messages = deepcopy(messages)
            history_compaction_state.update(
                {
                    "effective_enabled": effective_enabled,
                    "active": False,
                    "full_chars": full_chars,
                    "model_chars": full_chars,
                    "covered_message_count": 0,
                }
            )
            if state is not None:
                state.history_compaction = deepcopy(history_compaction_state)
                state.full_message_count = len(messages)
                state.model_message_count = len(model_messages)
            return finalize_model_messages(model_messages)

        source_messages = messages[1:boundary]
        source_sha = _canonical_sha256(source_messages)
        summary = history_compaction_state.get("summary")
        summary_source = history_compaction_state.get("source")
        summary_error = None
        generated = False
        if source_sha != history_compaction_state.get("source_sha256") or not isinstance(summary, str):
            generated = True
            summary_started = perf_counter()
            summary_source = config["mode"]
            source_text = _history_source_text(source_messages)
            relevant_extract = _query_relevant_history_extract(
                source_text,
                current_user_turn["content"],
                max(400, config["target_chars"] // 2),
            )
            try:
                if config["mode"] == "llm" and execution_mode == "integrated":
                    chunk_size = min(12_000, max(2_000, config["trigger_chars"]))
                    chunks = [
                        source_text[index : index + chunk_size]
                        for index in range(0, len(source_text), chunk_size)
                    ] or [""]
                    current_question = current_user_turn["content"]

                    def request_history_summary(
                        source_context: str,
                        instruction: str,
                    ) -> str:
                        summary_call_index = history_compaction_state["summary_llm_call_count"] + 1
                        summary_prompt = [
                            {
                                "role": "system",
                                "content": (
                                    "You are B1's history compactor. Summarize only the supplied prior "
                                    "conversation evidence. Preserve names, numbers, paths, decisions, successful "
                                    "tool conclusions, and errors. Prioritize facts relevant to the current question. "
                                    "Do not invent facts and do not request tools. Return plain text only.\n\n"
                                    f"Current question:\n{current_question}\n\n"
                                    f"High-priority query-relevant extracts:\n{relevant_extract}\n\n"
                                    f"Prior context to summarize:\n{source_context}\n\n"
                                    f"Output requirement:\n{instruction}"
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    "Condense the supplied context into a factual digest focused on the current question."
                                ),
                            },
                        ]
                        summary_result = generate_ai_message(
                            str(model_file),
                            summary_prompt,
                            [],
                            mode,
                            str(output_dir / "history_compaction"),
                            f"summary_{summary_call_index:03d}",
                        )
                        history_compaction_state["summary_llm_call_count"] = summary_call_index
                        if not isinstance(summary_result, dict):
                            raise ValueError("B4 history summarizer returned a non-object result")
                        summary_message = summary_result.get("ai_message", {})
                        if (
                            summary_result.get("status") != "success"
                            or not isinstance(summary_message, dict)
                            or not isinstance(summary_message.get("content"), str)
                            or not summary_message["content"].strip()
                            or summary_message.get("tool_calls")
                        ):
                            raise ValueError("B4 history summarizer did not return plain successful content")
                        return summary_message["content"].strip()

                    partial_summaries: list[str] = []
                    for chunk_index, chunk in enumerate(chunks, start=1):
                        per_chunk_target = max(300, config["target_chars"] // len(chunks))
                        partial_summaries.append(
                            request_history_summary(
                                chunk,
                                (
                                    f"Produce summary part {chunk_index}/{len(chunks)} in at most "
                                    f"{per_chunk_target} characters."
                                ),
                            )
                        )
                    summary = "\n".join(partial_summaries)
                    if len(chunks) > 1:
                        summary = request_history_summary(
                            summary,
                            f"Consolidate the summary parts into at most {config['target_chars']} characters.",
                        )
                    summary = _summary_with_extract(
                        summary,
                        relevant_extract,
                        config["target_chars"],
                    )
                else:
                    if config["mode"] == "llm" and execution_mode != "integrated":
                        warning = "fixture mode uses deterministic history compaction"
                        if warning not in warnings:
                            warnings.append(warning)
                    summary = _deterministic_history_summary(
                        source_messages,
                        config["target_chars"],
                    )
                    summary = _summary_with_extract(
                        summary,
                        relevant_extract,
                        config["target_chars"],
                    )
                    summary_source = "deterministic"
            except Exception as exc:
                summary_error = _error_payload(exc)
                if config["fallback"] != "deterministic":
                    raise
                summary = _deterministic_history_summary(
                    source_messages,
                    config["target_chars"],
                )
                summary = _summary_with_extract(
                    summary,
                    relevant_extract,
                    config["target_chars"],
                )
                summary_source = "deterministic_fallback"
                warning = f"history compaction LLM failed; deterministic fallback used: {exc}"
                if warning not in warnings:
                    warnings.append(warning)
            event = {
                "timestamp": now_iso(),
                "user_turn_id": current_user_turn["turn_id"],
                "source": summary_source,
                "source_sha256": source_sha,
                "covered_message_count": len(source_messages),
                "full_chars_before": full_chars,
                "summary_chars": len(summary),
                "error": summary_error,
            }
            history_compaction_state["events"].append(event)
            _record_module_call(
                module_calls,
                "B4" if config["mode"] == "llm" else "B1",
                "summarize_history",
                {
                    "source_message_count": len(source_messages),
                    "source_chars": len(_history_source_text(source_messages)),
                    "target_chars": config["target_chars"],
                    "requested_mode": config["mode"],
                },
                "success" if summary_error is None else "fallback",
                summary_started,
                {
                    "source": summary_source,
                    "summary_chars": len(summary),
                    "summary_sha256": _sha256_text(summary),
                },
                error=summary_error,
            )

        model_messages = _model_messages_with_summary(messages, boundary, summary)
        history_compaction_state.update(
            {
                "effective_enabled": True,
                "active": True,
                "source": summary_source,
                "source_sha256": source_sha,
                "summary": summary,
                "summary_sha256": _sha256_text(summary),
                "covered_message_count": len(source_messages),
                "full_chars": full_chars,
                "model_chars": _messages_char_count(model_messages),
            }
        )
        if state is not None:
            state.history_compaction = deepcopy(history_compaction_state)
            state.full_message_count = len(messages)
            state.model_message_count = len(model_messages)
        if generated:
            _write_checkpoint(
                state,
                runtime,
                output_dir,
                messages,
                turns,
                selected_memory,
                tools_schema,
                state_history,
                checkpoints,
                module_calls,
                recovery,
                checkpoint_enabled,
            )
        return finalize_model_messages(model_messages)

    while not resume_terminal:
        turn_start = perf_counter()
        replaying_tool_batch = resume_tool_batch is not None
        next_turn_index = llm_calls if replaying_tool_batch else llm_calls + 1
        llm_attempt = 0
        if replaying_tool_batch:
            ai_message = next(
                (
                    deepcopy(message)
                    for message in reversed(messages)
                    if message.get("role") == "assistant" and message.get("tool_calls")
                ),
                None,
            )
            if ai_message is None:
                raise ValueError("checkpoint tool batch has no matching AIMessage")
            stored_calls = resume_tool_batch.get("tool_calls")
            if stored_calls != ai_message.get("tool_calls"):
                raise ValueError("checkpoint tool batch does not match the pending AIMessage")
            llm_status = "success"
            _transition(
                state,
                state_history,
                "EXECUTING",
                f"resume {resume_tool_batch['status']} tool batch",
                turn_index=llm_calls,
            )
        else:
            ai_message = None
            llm_status = "error"
            _transition(
                state,
                state_history,
                "PLANNING",
                "request next AIMessage",
                turn_index=next_turn_index,
            )
        llm_error = None
        while True:
            if replaying_tool_batch:
                break
            if llm_calls >= runtime["max_total_llm_calls"]:
                status, final_answer, terminal_error, terminal_phase = _finish_failure(
                    "MaxTotalLLMCallsExceeded",
                    f"max_total_llm_calls={runtime['max_total_llm_calls']} reached",
                    runtime,
                    selected_memory,
                    messages,
                    recovery,
                )
                _transition(
                    state,
                    state_history,
                    terminal_phase,
                    "global LLM call budget exhausted",
                    turn_index=llm_calls,
                )
                break
            llm_attempt += 1
            llm_calls += 1
            llm_started = perf_counter()
            model_messages = build_model_messages()
            if execution_mode == "fixture":
                try:
                    if llm_calls > len(fixture_data["ai_messages"]):
                        raise ValueError("fixture AIMessage sequence ended before a final answer")
                    ai_message = deepcopy(fixture_data["ai_messages"][llm_calls - 1])
                    validate_ai_message(ai_message)
                    llm_status = "success"
                    llm_error = None
                except Exception as exc:
                    ai_message = None
                    llm_status = "error"
                    llm_error = _error_payload(exc)
                _record_module_call(
                    module_calls,
                    "fixture",
                    "next_ai_message",
                    {"llm_call_index": llm_calls},
                    llm_status,
                    llm_started,
                    _summarize_ai_message(ai_message),
                    error=llm_error if llm_status != "success" else None,
                )
            else:
                try:
                    llm_result = generate_ai_message(
                        str(model_file),
                        model_messages,
                        tools_schema,
                        mode,
                        str(output_dir / "llm_calls"),
                        f"llm_call_{llm_calls:03d}",
                    )
                    if not isinstance(llm_result, dict) or not isinstance(llm_result.get("ai_message"), dict):
                        raise ValueError("B4 result must contain an ai_message object")
                    ai_message = llm_result["ai_message"]
                    validate_ai_message(ai_message)
                    llm_status = llm_result.get("status") or "success"
                    llm_error = llm_result.get("error")
                except Exception as exc:
                    ai_message = None
                    llm_status = "error"
                    llm_error = _error_payload(exc)
                _record_module_call(
                    module_calls,
                    "B4",
                    "generate_ai_message",
                    {
                        "model_config": str(model_file),
                        "message_count": len(model_messages),
                        "full_message_count": len(messages),
                        "model_message_chars": _messages_char_count(model_messages),
                        "tool_count": len(tools_schema or []),
                        "mode": mode,
                        "llm_call_index": llm_calls,
                        "memory_injection": deepcopy(last_memory_injection_decision),
                    },
                    llm_status,
                    llm_started,
                    _summarize_ai_message(ai_message),
                    f"llm_calls/llm_call_{llm_calls:03d}_ai_message.json",
                    llm_error if llm_status != "success" else None,
                )
            if llm_status == "success":
                break
            turns.append(
                {
                    "turn_index": llm_calls,
                    "user_turn_index": current_user_turn_index,
                    "user_turn_id": current_user_turn["turn_id"],
                    "ai_message": ai_message or {},
                    "llm_status": llm_status,
                    "llm_error": llm_error,
                    "tool_messages": [],
                    "latency_ms": round((perf_counter() - turn_start) * 1000, 3),
                }
            )
            if _retry_enabled(runtime) and llm_attempt < runtime["retry_policy"]["max_attempts_per_tool"]:
                recovery["llm_retry_count"] += 1
                if state is not None:
                    state.retry_counts[f"B4:{next_turn_index}"] = llm_attempt
                _transition(
                    state,
                    state_history,
                    "RETRYING",
                    "B4 returned an invalid or error AIMessage; retrying",
                    turn_index=llm_calls,
                    started=llm_started,
                )
                _sync_state(state, messages, selected_memory, tools_schema, llm_calls, tool_rounds, turns, warnings, terminal_error, final_answer, schema_path)
                _write_checkpoint(state, runtime, output_dir, messages, turns, selected_memory, tools_schema, state_history, checkpoints, module_calls, recovery, checkpoint_enabled)
                continue
            status, final_answer, terminal_error, terminal_phase = _finish_failure(
                "LLMParseError",
                "B4 failed to return a valid successful AIMessage.",
                runtime,
                selected_memory,
                messages,
                recovery,
            )
            _transition(state, state_history, terminal_phase, "B4 failed after retry budget", turn_index=llm_calls)
            break
        if status != "success":
            if complete_user_turn(status, final_answer, terminal_error):
                continue
            break
        if not replaying_tool_batch:
            _sync_b4_execution_state(
                state,
                ai_message,
                current_user_turn["turn_id"],
                llm_calls,
                warnings,
            )
            messages.append(ai_message)
        turn = {
            "turn_index": llm_calls,
            "user_turn_index": current_user_turn_index,
            "user_turn_id": current_user_turn["turn_id"],
            "ai_message": ai_message,
            "llm_status": llm_status,
            "llm_error": llm_error,
            "tool_messages": [],
            "latency_ms": None,
        }
        tool_calls = ai_message.get("tool_calls", [])
        if not tool_calls:
            final_answer = ai_message["content"]
            print(f"content: {final_answer}")
            turn["latency_ms"] = round((perf_counter() - turn_start) * 1000, 3)
            turns.append(turn)
            if complete_user_turn("success", final_answer, None):
                continue
            break
        if current_user_tool_rounds >= runtime["max_turns"]:
            requested = ", ".join(call.get("name", "unknown") for call in tool_calls)
            message = (
                "任务因超过最大工具调用轮次而终止，"
                f"最后一次模型仍请求调用工具：{requested}。"
            )
            status, final_answer, terminal_error, terminal_phase = _finish_failure(
                "MaxTurnsExceeded",
                message,
                runtime,
                selected_memory,
                messages,
                recovery,
            )
            terminal_error["unexecuted_tool_calls"] = tool_calls
            turn["latency_ms"] = round((perf_counter() - turn_start) * 1000, 3)
            turns.append(turn)
            _transition(state, state_history, terminal_phase, "max_turns reached before executing requested tools", llm_calls)
            if complete_user_turn(status, final_answer, terminal_error):
                continue
            break
        if len(all_tool_messages) + len(tool_calls) > runtime["max_total_tool_calls"]:
            status, final_answer, terminal_error, terminal_phase = _finish_failure(
                "MaxTotalToolCallsExceeded",
                f"max_total_tool_calls={runtime['max_total_tool_calls']} would be exceeded",
                runtime,
                selected_memory,
                messages,
                recovery,
            )
            terminal_error["unexecuted_tool_calls"] = tool_calls
            turn["latency_ms"] = round((perf_counter() - turn_start) * 1000, 3)
            turns.append(turn)
            _transition(
                state,
                state_history,
                terminal_phase,
                "global tool call budget exhausted",
                llm_calls,
            )
            if complete_user_turn(status, final_answer, terminal_error):
                continue
            break
        _transition(state, state_history, "EXECUTING", "execute AIMessage tool_calls in order", turn_index=llm_calls)
        batch_started = perf_counter()
        batch_id = (
            resume_tool_batch["batch_id"]
            if replaying_tool_batch
            else _build_batch_id(runtime["conversation_id"], llm_calls, tool_calls)
        )
        if not replaying_tool_batch:
            runtime["_tool_batch_state"] = {
                "status": "pending",
                "batch_id": batch_id,
                "llm_call_index": llm_calls,
                "tool_calls": deepcopy(tool_calls),
            }
            _sync_state(
                state,
                messages,
                selected_memory,
                tools_schema,
                llm_calls,
                tool_rounds,
                turns,
                warnings,
                terminal_error,
                final_answer,
                schema_path,
            )
            _write_checkpoint(
                state,
                runtime,
                output_dir,
                messages,
                turns,
                selected_memory,
                tools_schema,
                state_history,
                checkpoints,
                module_calls,
                recovery,
                checkpoint_enabled,
            )
        previous_batch_status = (
            resume_tool_batch.get("status") if replaying_tool_batch else "pending"
        )
        runtime["_tool_batch_state"] = {
            "status": "running",
            "batch_id": batch_id,
            "llm_call_index": llm_calls,
            "tool_calls": deepcopy(tool_calls),
        }
        _sync_tool_execution_state(state, runtime)
        _write_checkpoint(
            state,
            runtime,
            output_dir,
            messages,
            turns,
            selected_memory,
            tools_schema,
            state_history,
            checkpoints,
            module_calls,
            recovery,
            checkpoint_enabled,
        )
        module_name = "fixture" if execution_mode == "fixture" else "B3"
        batch_output_path = None
        try:
            if (
                replaying_tool_batch
                and previous_batch_status == "running"
                and not _batch_is_replay_safe(tool_calls, tools_file)
            ):
                tool_messages = [
                    _make_uncertain_tool_message(tool_call) for tool_call in tool_calls
                ]
                batch_report = {
                    "batch_id": batch_id,
                    "conversation_id": runtime["conversation_id"],
                    "toolset": runtime["toolset"],
                    "schema_mode": (
                        tool_execution_config["effective"]["schema_mode"]
                        if tool_execution_config
                        else "fixture"
                    ),
                    "source": "checkpoint_running_guard",
                    "status": "error",
                    "call_count": len(tool_messages),
                    "calls": [
                        {
                            "input_index": index,
                            "tool_call_id": message.get("tool_call_id"),
                            "name": message.get("name"),
                            "status": "error",
                            "cache_hit": False,
                            "attempts": 0,
                            "retry_count": 0,
                            "tool_version": None,
                            "latency_ms": 0.0,
                        }
                        for index, message in enumerate(tool_messages)
                    ],
                    "error": {
                        "code": "EXECUTION_STATE_UNCERTAIN",
                        "message": "non-read-only running batch was not replayed",
                    },
                }
            elif execution_mode == "fixture":
                tool_messages = _fixture_tool_messages(
                    tool_calls, fixture_data["tool_messages"]
                )
                batch_report = {
                    "batch_id": batch_id,
                    "conversation_id": runtime["conversation_id"],
                    "toolset": runtime["toolset"],
                    "schema_mode": "fixture",
                    "source": "fixture",
                    "status": "completed",
                    "call_count": len(tool_messages),
                    "calls": [
                        {
                            "input_index": index,
                            "tool_call_id": message.get("tool_call_id"),
                            "name": message.get("name"),
                            "status": _tool_message_status(message),
                            "cache_hit": False,
                            "attempts": 1,
                            "retry_count": 0,
                            "tool_version": None,
                            "latency_ms": _tool_message_summary(message).get("latency_ms"),
                        }
                        for index, message in enumerate(tool_messages)
                    ],
                }
            else:
                context_for_batch = tool_execution_context
                if context_for_batch is None:
                    context_config = tool_execution_config["context"]
                    context_for_batch = ToolExecutionContext(
                        runtime["conversation_id"],
                        cache_max_entries=context_config["cache_max_entries"],
                        cache_ttl_seconds=context_config["cache_ttl_seconds"],
                    )
                batch_dir = output_dir / "tool_batches" / batch_id
                result_messages = execute_tool_calls_func(
                    tool_calls,
                    str(tools_file),
                    runtime["toolset"],
                    str(batch_dir),
                    conversation_id=runtime["conversation_id"],
                    execution_context=context_for_batch,
                    schema_mode=tool_execution_config["effective"]["schema_mode"],
                    enable_cache=tool_execution_config["effective"]["enable_cache"],
                    enable_retry=tool_execution_config["effective"]["enable_retry"],
                    max_attempts=tool_execution_config["effective"]["max_attempts"],
                    batch_id=batch_id,
                )
                if not isinstance(result_messages, list) or len(result_messages) != len(tool_calls):
                    raise ValueError(
                        "B3 execute_tool_calls must return one ToolMessage per input call"
                    )
                tool_messages = result_messages
                batch_report = context_for_batch.get_batch_report(batch_id)
                batch_output_path = f"tool_batches/{batch_id}/tool_batch_report.json"
        except Exception as exc:
            latency_ms = round((perf_counter() - batch_started) * 1000, 3)
            tool_messages = [
                _make_error_tool_message(tool_call, exc, latency_ms)
                for tool_call in tool_calls
            ]
            batch_report = {
                "batch_id": batch_id,
                "conversation_id": runtime["conversation_id"],
                "toolset": runtime["toolset"],
                "schema_mode": (
                    tool_execution_config["effective"]["schema_mode"]
                    if tool_execution_config
                    else "fixture"
                ),
                "source": "B1_wrapper_error",
                "status": "error",
                "call_count": len(tool_messages),
                "calls": [
                    {
                        "input_index": index,
                        "tool_call_id": message.get("tool_call_id"),
                        "name": message.get("name"),
                        "status": "error",
                        "cache_hit": False,
                        "attempts": 0,
                        "retry_count": 0,
                        "tool_version": None,
                        "latency_ms": latency_ms,
                    }
                    for index, message in enumerate(tool_messages)
                ],
                "error": _error_payload(exc),
            }
        tool_error_seen = any(
            _tool_message_status(message) == "error" for message in tool_messages
        )
        for call_report in batch_report["calls"]:
            call_id = call_report.get("tool_call_id") or "unknown"
            retry_count = int(call_report.get("retry_count") or 0)
            recovery["tool_retry_counts"][call_id] = retry_count
            if state is not None:
                state.retry_counts[call_id] = retry_count
        _record_module_call(
            module_calls,
            module_name,
            "execute_tool_batch",
            {
                "batch_id": batch_id,
                "tool_call_count": len(tool_calls),
                "tool_call_ids": [call.get("id") for call in tool_calls],
                "toolset": runtime["toolset"],
                "tool_execution": (
                    deepcopy(tool_execution_config["effective"])
                    if tool_execution_config
                    else {"source": "fixture"}
                ),
            },
            "error" if tool_error_seen else "success",
            batch_started,
            batch_report,
            batch_output_path,
            batch_report.get("error") if batch_report.get("status") == "error" else None,
        )
        tool_rounds += 1
        current_user_tool_rounds += 1
        messages.extend(tool_messages)
        all_tool_messages.extend(tool_messages)
        turn["tool_messages"] = tool_messages
        turn["latency_ms"] = round((perf_counter() - turn_start) * 1000, 3)
        turns.append(turn)
        runtime["_tool_batch_state"] = {
            "status": "completed",
            "batch_id": batch_id,
            "llm_call_index": llm_calls,
            "tool_calls": deepcopy(tool_calls),
            "report": deepcopy(batch_report),
        }
        resume_tool_batch = None
        _sync_state(state, messages, selected_memory, tools_schema, llm_calls, tool_rounds, turns, warnings, terminal_error, final_answer, schema_path)
        _write_checkpoint(state, runtime, output_dir, messages, turns, selected_memory, tools_schema, state_history, checkpoints, module_calls, recovery, checkpoint_enabled)
        if tool_error_seen:
            if _replan_enabled(runtime) and runtime["retry_policy"]["replan_on_tool_error"]:
                recovery["replan_triggered"] = True
                _transition(state, state_history, "REFLECTING", "tool error appended for B4 replan", turn_index=llm_calls)
                continue
            status, final_answer, terminal_error, terminal_phase = _finish_failure(
                "ToolExecutionError",
                "Tool execution failed after retry budget and replan_on_tool_error=false.",
                runtime,
                selected_memory,
                messages,
                recovery,
            )
            _transition(state, state_history, terminal_phase, "tool failure reached terminal recovery policy", llm_calls)
            if complete_user_turn(status, final_answer, terminal_error):
                continue
            break
        _transition(state, state_history, "REFLECTING", "tool results appended for next planning step", turn_index=llm_calls)

    if status == "success" and had_user_turn_errors:
        status = "partial"
    if state is not None:
        state.current_user_turn_index = current_user_turn_index
        state.current_user_turn_id = current_user_turn["turn_id"]
        state.user_turn_results = deepcopy(user_turn_results)
        state.completed_user_turn_ids = list(completed_user_turn_ids)
        state.prompt_state = deepcopy(prompt_state)
        state.prompt_history = deepcopy(prompt_history)
        state.history_compaction = deepcopy(history_compaction_state)
    _sync_state(state, messages, selected_memory, tools_schema, llm_calls, tool_rounds, turns, warnings, terminal_error, final_answer, schema_path)
    write_json(messages, output_dir / "messages.json")
    write_text(
        "".join(
            json.dumps(message, ensure_ascii=False, sort_keys=True) + "\n"
            for message in messages
        ),
        output_dir / "messages_full.jsonl",
    )
    if execution_mode == "integrated":
        write_json(all_tool_messages, output_dir / "tool_messages.json")
    write_text(final_answer.strip() + "\n", output_dir / "final_answer.md")
    memory_save = {"requested": runtime["save_memory"], "status": "not_requested"}
    episode_save = {"status": "not_attempted"}
    if status != "success" and runtime["save_memory"] != "none":
        memory_save = {"requested": runtime["save_memory"], "status": "skipped", "reason": status}
    _transition(state, state_history, "SAVING_MEMORY", "prepare memory save or skip", started=perf_counter())

    def build_trace() -> dict:
        return {
            "conversation_id": runtime["conversation_id"],
            "execution_mode": execution_mode,
            "status": status,
            "toolset": runtime["toolset"],
            "max_turns": runtime["max_turns"],
            "max_total_llm_calls": runtime["max_total_llm_calls"],
            "max_total_tool_calls": runtime["max_total_tool_calls"],
            "tool_rounds_used": tool_rounds,
            "llm_call_count": llm_calls,
            "user_turn_count": len(conversation_turns),
            "completed_user_turn_ids": list(completed_user_turn_ids),
            "user_turn_results": deepcopy(user_turn_results),
            "prompt_state": deepcopy(prompt_state),
            "prompt_history": deepcopy(prompt_history),
            "history_compaction": deepcopy(history_compaction_state),
            "memory_injection_mode": runtime["memory_injection_mode"],
            "memory_injection_decisions": deepcopy(memory_injection_decisions),
            "memory_injection_decisions_path": "memory_injection_decisions.jsonl",
            "full_message_count": len(messages),
            "model_message_count": (
                state.model_message_count if state is not None else len(messages)
            ),
            "messages_full_path": "messages_full.jsonl",
            "turns": turns,
            "final_answer_path": "final_answer.md",
            "memory_save": memory_save,
            "episode_save": episode_save,
            "tools_schema_path": schema_path,
            "tools_schema_summary": _summarize_tools_schema(tools_schema, schema_path),
            "warnings": warnings,
            "error": terminal_error,
            "state_history": state_history,
            "checkpoints": checkpoints,
            "ablation_config": runtime["ablation"],
            "tool_execution_config": deepcopy(tool_execution_config),
            "tool_execution_summary": (
                deepcopy(runtime["_tool_execution_context"].metrics.snapshot())
                if runtime.get("_tool_execution_context") is not None
                else {}
            ),
            "tool_batch_state": deepcopy(runtime.get("_tool_batch_state")),
            "context_restored": bool(state and state.context_restored),
            "module_calls": module_calls,
            "recovery": recovery,
            "agent_state_path": "agent_state_final.json" if agent_state_enabled else None,
        }

    _sync_state(state, messages, selected_memory, tools_schema, llm_calls, tool_rounds, turns, warnings, terminal_error, final_answer, schema_path)
    _write_checkpoint(state, runtime, output_dir, messages, turns, selected_memory, tools_schema, state_history, checkpoints, module_calls, recovery, checkpoint_enabled)
    write_json(build_trace(), output_dir / "trace.json")

    saved_memory = None
    if execution_mode == "integrated" and runtime["save_memory"] != "none" and status == "success":
        save_started = perf_counter()
        try:
            from b5_memory import save_memory

            saved_memory = save_memory(
                str(memory_file),
                runtime["conversation_id"],
                runtime["save_memory"],
                str(output_dir / "messages.json"),
                str(output_dir / "trace.json"),
                str(output_dir / "final_answer.md"),
                str(output_dir),
            )
            memory_save = {"requested": runtime["save_memory"], "status": "success"}
            _record_module_call(
                module_calls,
                "B5",
                "save_memory",
                {"memory_config": str(memory_file), "conversation_id": runtime["conversation_id"], "mode": runtime["save_memory"]},
                "success",
                save_started,
                {"saved": bool(saved_memory)},
                "saved_memory.json",
            )
        except Exception as exc:
            memory_save = {
                "requested": runtime["save_memory"],
                "status": "error",
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
            warnings.append("memory save failed")
            _record_module_call(
                module_calls,
                "B5",
                "save_memory",
                {"memory_config": str(memory_file), "conversation_id": runtime["conversation_id"], "mode": runtime["save_memory"]},
                "error",
                save_started,
                error=_error_payload(exc),
            )
            if status == "success":
                status = "partial"
    if execution_mode == "integrated":
        episode_started = perf_counter()
        try:
            from b5_memory import EpisodeStore, _memory_paths

            episode_trace = build_trace()
            episode_store = EpisodeStore(_memory_paths(str(memory_file))["episodes"])
            episode_task_id = runtime.get("episode_task_id") or runtime["conversation_id"]
            resume_episode_id = runtime.get("resume_episode_id")
            if isinstance(resume_episode_id, str) and resume_episode_id.startswith("ep_"):
                episode_task_id = resume_episode_id[3:]
            episode_archive_status = "completed" if status in {"success", "partial"} else "failed" if status == "failed" else status
            episode_id = episode_store.save_episode(
                task_id=episode_task_id,
                plan=_episode_plan_from_turns(turns, state),
                task_desc=_episode_task_desc(runtime, status, final_answer, warnings, selected_memory),
                actions=_episode_actions_from_turns(turns, terminal_error),
                results=_episode_results(status, final_answer, user_turn_results, episode_trace, terminal_error),
                reflection=json.dumps(recovery, ensure_ascii=False, default=str),
                status=episode_archive_status,
                conversation_id=runtime["conversation_id"],
            )
            episode_save = {"status": "success", "episode_id": episode_id}
            _record_module_call(
                module_calls,
                "B5",
                "save_episode",
                {"memory_config": str(memory_file), "conversation_id": runtime["conversation_id"]},
                "success",
                episode_started,
                episode_save,
            )
        except Exception as exc:
            episode_save = {
                "status": "error",
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
            warnings.append("episode save failed")
            _record_module_call(
                module_calls,
                "B5",
                "save_episode",
                {"memory_config": str(memory_file), "conversation_id": runtime["conversation_id"]},
                "error",
                episode_started,
                error=_error_payload(exc),
            )
            if status == "success":
                status = "partial"

    terminal_phase = "DONE" if status in {"success", "partial"} else "DEGRADED_DONE" if status == "degraded_done" else "FAILED"
    _transition(state, state_history, terminal_phase, f"runtime completed with status={status}")
    _sync_state(state, messages, selected_memory, tools_schema, llm_calls, tool_rounds, turns, warnings, terminal_error, final_answer, schema_path)
    _sync_tool_execution_state(state, runtime)
    _write_checkpoint(state, runtime, output_dir, messages, turns, selected_memory, tools_schema, state_history, checkpoints, module_calls, recovery, checkpoint_enabled)
    if agent_state_enabled and state is not None:
        write_json(asdict(state), output_dir / "agent_state_final.json")
    trace = build_trace()
    write_json(trace, output_dir / "trace.json")

    result = {
        "conversation_id": runtime["conversation_id"],
        "execution_mode": execution_mode,
        "status": trace["status"],
        "final_answer": final_answer,
        "user_turn_results": deepcopy(user_turn_results),
        "messages_path": str(output_dir / "messages.json"),
        "messages_full_path": str(output_dir / "messages_full.jsonl"),
        "trace_path": str(output_dir / "trace.json"),
        "final_answer_path": str(output_dir / "final_answer.md"),
        "agent_state_path": str(output_dir / "agent_state_final.json") if agent_state_enabled else None,
        "selected_memory": selected_memory,
        "memory_injection_decisions_path": str(
            output_dir / "memory_injection_decisions.jsonl"
        ),
        "saved_memory": saved_memory,
        "saved_episode": episode_save,
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }
    if execution_mode == "integrated":
        append_jsonl(
            {
                "timestamp": now_iso(),
                "conversation_id": runtime["conversation_id"],
                "execution_mode": execution_mode,
                "status": trace["status"],
                "llm_mode": mode,
                "tool_rounds_used": tool_rounds,
                "llm_call_count": llm_calls,
                "memory_injection_mode": runtime["memory_injection_mode"],
                "elapsed_ms": result["elapsed_ms"],
            },
            output_dir / "runtime_log.jsonl",
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local Agent message and tool loop.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--tools_config")
    parser.add_argument("--memory_config")
    parser.add_argument("--model_config")
    parser.add_argument("--llm_mode", choices=["mock", "prompt_json"], default=None)
    parser.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_agent(
            str(resolve_cli_path(args.input)),
            str(resolve_cli_path(args.tools_config)) if args.tools_config else None,
            str(resolve_cli_path(args.memory_config)) if args.memory_config else None,
            str(resolve_cli_path(args.model_config)) if args.model_config else None,
            str(resolve_cli_path(args.outdir)),
            args.llm_mode,
        )
        print(result["final_answer_path"])
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
