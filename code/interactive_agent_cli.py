from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from b1_agent_runtime import run_agent
from common.io_utils import append_jsonl, read_json, read_text, write_json, write_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOLS_CONFIG = PROJECT_ROOT / "configs" / "tools.yaml"
DEFAULT_MEMORY_CONFIG = PROJECT_ROOT / "configs" / "memory.yaml"
DEFAULT_MODEL_CONFIG = PROJECT_ROOT / "configs" / "model.yaml"
DEFAULT_SYSTEM_PROMPT = PROJECT_ROOT / "prompts" / "local_tool_agent.txt"
DEFAULT_OUTDIR = PROJECT_ROOT / "outputs" / "full_pipeline_cli"
OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
SUCCESS_STATUS = "success"


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an interactive B1-B5 Agent session through B1 run_agent()."
    )
    parser.add_argument(
        "--tools_config",
        "--tools-config",
        dest="tools_config",
        default=str(DEFAULT_TOOLS_CONFIG),
    )
    parser.add_argument(
        "--memory_config",
        "--memory-config",
        dest="memory_config",
        default=str(DEFAULT_MEMORY_CONFIG),
    )
    parser.add_argument(
        "--model_config",
        "--model-config",
        dest="model_config",
        default=str(DEFAULT_MODEL_CONFIG),
    )
    parser.add_argument(
        "--system_prompt",
        "--system-prompt",
        dest="system_prompt",
        default=str(DEFAULT_SYSTEM_PROMPT),
    )
    parser.add_argument("--toolset", default="basic_tools")
    parser.add_argument(
        "--memory_injection_mode",
        "--memory-injection-mode",
        dest="memory_injection_mode",
        choices=["legacy", "off", "phase_aware"],
        default="phase_aware",
    )
    parser.add_argument(
        "--save_memory",
        "--save-memory",
        dest="save_memory",
        choices=["none", "conversation", "global"],
        default="conversation",
    )
    parser.add_argument("--max_turns", "--max-turns", dest="max_turns", type=_positive_int, default=3)
    parser.add_argument(
        "--selected_memory_id",
        "--selected-memory-id",
        dest="selected_memory_ids",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--use_global_memory",
        "--use-global-memory",
        dest="use_global_memory",
        action="store_true",
    )
    parser.add_argument(
        "--conversation_prefix",
        "--conversation-prefix",
        dest="conversation_prefix",
        default="cli",
    )
    parser.add_argument(
        "--llm_mode",
        "--llm-mode",
        dest="llm_mode",
        choices=["mock", "prompt_json"],
        default="prompt_json",
    )
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument(
        "--once",
        help="Run one natural-language task non-interactively, then exit.",
    )
    parser.add_argument(
        "--once_file",
        "--once-file",
        dest="once_file",
        help="Read one UTF-8 natural-language task from a text file, then exit.",
    )
    parser.add_argument("--no_color", "--no-color", dest="no_color", action="store_true")
    return parser


def _resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    for field in (
        "tools_config",
        "memory_config",
        "model_config",
        "system_prompt",
        "outdir",
    ):
        setattr(args, field, str(Path(getattr(args, field)).expanduser().resolve()))
    return args


def validate_startup(args: argparse.Namespace) -> None:
    for field in ("tools_config", "memory_config", "model_config", "system_prompt"):
        path = Path(getattr(args, field))
        if not path.is_file():
            raise FileNotFoundError(f"{field} does not exist: {path}")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.conversation_prefix):
        raise ValueError(
            "conversation_prefix may contain only letters, numbers, dot, underscore, and hyphen"
        )
    if any(not isinstance(item, str) or not item for item in args.selected_memory_ids):
        raise ValueError("selected_memory_id values must be non-empty strings")
    if args.once is not None and args.once_file is not None:
        raise ValueError("--once and --once-file cannot be used together")
    if args.llm_mode == "prompt_json":
        missing = [
            name
            for name in ("torch", "transformers")
            if importlib.util.find_spec(name) is None
        ]
        if missing:
            raise RuntimeError(
                "prompt_json requires the model Python environment; missing: "
                + ", ".join(missing)
                + f". Current interpreter: {sys.executable}. Install requirements.txt in Python 3.10."
            )
    Path(args.outdir).mkdir(parents=True, exist_ok=True)


def build_runtime_payload(
    args: argparse.Namespace,
    user_input: str,
    conversation_id: str,
    conversation_turns: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    text = user_input.strip()
    if not text:
        raise ValueError("user input must be a non-empty string")
    payload = {
        "execution_mode": "integrated",
        "conversation_id": conversation_id,
        "system_prompt_path": args.system_prompt,
        "selected_memory_ids": list(args.selected_memory_ids),
        "use_global_memory": bool(args.use_global_memory),
        "memory_injection_mode": args.memory_injection_mode,
        "toolset": args.toolset,
        "max_turns": args.max_turns,
        "save_memory": args.save_memory,
        "enable_agent_state": True,
        "enable_checkpoint": False,
        "retry_policy": {
            "replan_on_tool_error": True,
            "degrade_on_failure": True,
        },
    }
    if conversation_turns:
        payload["conversation_turns"] = deepcopy(conversation_turns)
    else:
        payload["user_input"] = text
    return payload


def _needs_recent_context(user_input: str) -> bool:
    text = user_input.strip()
    lowered = text.lower()
    if any(marker in lowered for marker in ("continue", "resume", "previous", "above", "that", "it")):
        return True
    reference_markers = (
        "\u90a3\u4e2a",
        "\u8fd9\u4e2a",
        "\u5b83",
        "\u5b83\u7684",
        "\u5176",
        "\u4e0a\u4e00\u4e2a",
        "\u521a\u624d",
        "\u7ee7\u7eed",
        "\u63a5\u7740",
        "\u5462",
    )
    if any(marker in text for marker in reference_markers):
        return True
    if re.search(r"^\s*(?:\u7b2c\s*)?(?:\d+|[零〇一二两三四五六七八九十百千万]+)\s*(?:\u9879|\u4e2a)?\s*(?:\u662f\u591a\u5c11|\u5462|\?)?\s*$", text):
        return True
    return False


def _is_low_value_context_task(task: dict[str, Any]) -> bool:
    previous_user = str(task.get("display_input", "")).strip().lower()
    previous_answer = str(task.get("final_answer", "")).strip().lower()
    greeting_inputs = {"hi", "hello", "hey", "\u4f60\u597d", "\u60a8\u597d"}
    if previous_user in greeting_inputs:
        return True
    if previous_answer in {"hello! how can i assist you today?", "hello! how can i help you today?"}:
        return True
    return False


def _with_recent_context(user_input: str, tasks: list[dict[str, Any]], max_items: int = 1) -> str:
    if not _needs_recent_context(user_input):
        return user_input
    successful_tasks = [
        task
        for task in tasks
        if task.get("status") == SUCCESS_STATUS
        and task.get("display_input")
        and task.get("final_answer")
        and not _is_low_value_context_task(task)
    ]
    if not successful_tasks:
        return user_input
    lines = [
        "Prior conversation context is provided only to resolve references in the current request.",
    ]
    for task in successful_tasks[-max_items:]:
        previous_user = str(task.get("display_input", "")).strip()
        previous_assistant = _shorten(str(task.get("final_answer", "")).strip(), 600)
        lines.append(f"Previous user: {previous_user}")
        lines.append(f"Previous assistant: {previous_assistant}")
    lines.append(f"Current user request: {user_input}")
    return "\n".join(lines)


def _is_recent_tasks_query(user_input: str) -> bool:
    text = user_input.strip()
    lowered = text.lower()
    if "recent" in lowered and "task" in lowered:
        return True
    if "\u6700\u8fd1" not in text:
        return False
    task_markers = (
        "\u4efb\u52a1",
        "\u505a\u4e86",
        "\u5b8c\u6210",
        "\u6267\u884c",
        "\u5e72\u4e86",
        "\u4ec0\u4e48",
    )
    report_markers = (
        "\u5217\u51fa",
        "\u56de\u987e",
        "\u770b\u770b",
        "\u7ed3\u679c",
        "\u56f0\u96be",
        "\u95ee\u9898",
        "\u9047\u5230",
        "\u5b8c\u6210",
    )
    return any(marker in text for marker in task_markers) and any(marker in text for marker in report_markers)


def _task_difficulty_summary(task: dict[str, Any]) -> str:
    if task.get("status") not in {SUCCESS_STATUS, "partial"}:
        error = task.get("error") or {}
        if isinstance(error, dict) and error.get("message"):
            return f"\u9047\u5230\u95ee\u9898\uff1a{_shorten(error.get('message'), 120)}"
        return f"\u9047\u5230\u95ee\u9898\uff1astatus={task.get('status', 'unknown')}"
    if int(task.get("tool_errors") or 0) > 0:
        return f"\u6709\u5de5\u5177\u9519\u8bef\uff1atool_error={task.get('tool_errors')}"
    if int(task.get("retry_count") or 0) > 0:
        return f"\u6709\u91cd\u8bd5\uff1aretries={task.get('retry_count')}"
    return "\u672a\u8bb0\u5f55\u660e\u663e\u56f0\u96be"


def _format_recent_tasks(tasks: list[dict[str, Any]], limit: int = 3) -> str:
    if not tasks:
        return "\u6682\u65f6\u6ca1\u6709\u53ef\u56de\u987e\u7684\u5df2\u6267\u884c\u4efb\u52a1\u3002"
    rows = []
    for task in tasks[-limit:]:
        answer = str(task.get("final_answer") or task.get("answer_excerpt") or "").strip()
        if not answer:
            answer = "\u65e0\u6700\u7ec8\u56de\u7b54"
        rows.append(
            f"- task_{int(task.get('task_index', 0)):03d}: "
            f"{task.get('display_input', '')} | status={task.get('status', 'unknown')} | "
            f"result={_shorten(answer, 220)} | "
            f"difficulty={_task_difficulty_summary(task)}"
        )
    return "\u6700\u8fd1\u4e09\u4e2a\u4efb\u52a1\u3001\u7ed3\u679c\u548c\u9047\u5230\u7684\u56f0\u96be\uff1a\n" + "\n".join(rows)


def _episode_difficulty_summary(episode: dict[str, Any]) -> str:
    results = episode.get("results") if isinstance(episode.get("results"), dict) else {}
    error = results.get("error")
    if isinstance(error, dict) and error.get("message"):
        return f"\u9047\u5230\u95ee\u9898\uff1a{_shorten(error.get('message'), 120)}"
    actions = episode.get("actions") if isinstance(episode.get("actions"), list) else []
    failed_actions = [
        action
        for action in actions
        if isinstance(action, dict) and action.get("status") in {"error", "failed", "unexecuted"}
    ]
    if failed_actions:
        names = ", ".join(str(action.get("name") or action.get("tool") or action.get("type")) for action in failed_actions[:3])
        return f"\u6709\u672a\u6210\u529f\u7684 action\uff1a{names}"
    return "\u672a\u8bb0\u5f55\u660e\u663e\u56f0\u96be"


def _format_recent_episode_tasks(memory_config: str, conversation_id: str, limit: int = 3) -> str | None:
    try:
        from b5_memory import EpisodeStore, _memory_paths

        store = EpisodeStore(_memory_paths(memory_config)["episodes"])
        metas = [
            item
            for item in store.list_all()
            if item.get("conversation_id") == conversation_id
        ]
        metas.sort(key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""), reverse=True)
        episodes = []
        for meta in metas:
            episode_id = meta.get("episode_id")
            if not isinstance(episode_id, str):
                continue
            episode = store.load_episode(episode_id)
            if isinstance(episode, dict):
                episodes.append(episode)
            if len(episodes) >= limit:
                break
    except Exception as exc:
        return f"B5 episode \u68c0\u7d22\u5931\u8d25\uff1a{type(exc).__name__}: {exc}"
    if not episodes:
        return None
    rows = []
    for episode in reversed(episodes):
        meta = episode.get("meta") if isinstance(episode.get("meta"), dict) else {}
        task = episode.get("task") if isinstance(episode.get("task"), dict) else {}
        results = episode.get("results") if isinstance(episode.get("results"), dict) else {}
        user_input = task.get("display_user_input") or task.get("user_input") or meta.get("task_id") or meta.get("episode_id")
        final_answer = str(results.get("final_answer") or task.get("final_answer") or "").strip()
        if not final_answer:
            final_answer = "\u65e0\u6700\u7ec8\u56de\u7b54"
        rows.append(
            f"- {meta.get('episode_id', 'unknown')}: "
            f"{user_input} | status={meta.get('status', results.get('status', 'unknown'))} | "
            f"result={_shorten(final_answer, 220)} | "
            f"difficulty={_episode_difficulty_summary(episode)}"
        )
    return "B5 episode \u4e2d\u6700\u8fd1\u4e09\u4e2a\u4efb\u52a1\u3001\u7ed3\u679c\u548c\u9047\u5230\u7684\u56f0\u96be\uff1a\n" + "\n".join(rows)


def _read_json_if_present(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return default


def _read_jsonl_if_present(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def _shorten(value: Any, limit: int = 180) -> str:
    text = value.strip() if isinstance(value, str) else str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _tool_records(trace: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for turn in trace.get("turns", []):
        if not isinstance(turn, dict):
            continue
        ai_message = turn.get("ai_message", {})
        calls = ai_message.get("tool_calls", []) if isinstance(ai_message, dict) else []
        messages = turn.get("tool_messages", [])
        message_by_id = {
            message.get("tool_call_id"): message
            for message in messages
            if isinstance(message, dict)
        }
        for call in calls:
            if not isinstance(call, dict):
                continue
            call_id = call.get("id")
            message = message_by_id.get(call_id, {})
            records.append(
                {
                    "tool_call_id": call_id,
                    "name": call.get("name"),
                    "args": call.get("args", {}),
                    "status": message.get("status", "not_executed"),
                }
            )
    return records


def collect_task_summary(result: dict[str, Any], task_dir: Path) -> dict[str, Any]:
    trace = _read_json_if_present(task_dir / "trace.json", {})
    state = _read_json_if_present(task_dir / "agent_state_final.json", {})
    selected = _read_json_if_present(task_dir / "selected_memory.json", {})
    tools = _tool_records(trace if isinstance(trace, dict) else {})
    tool_statuses = Counter(item.get("status", "unknown") for item in tools)
    module_calls = trace.get("module_calls", []) if isinstance(trace, dict) else []
    module_counts = Counter(
        str(item.get("module"))
        for item in module_calls
        if isinstance(item, dict) and item.get("module")
    )
    module_status_counts: dict[str, Counter[str]] = {}
    for item in module_calls:
        if not isinstance(item, dict) or not item.get("module"):
            continue
        module = str(item["module"])
        status = str(item.get("status", "unknown"))
        module_status_counts.setdefault(module, Counter())[status] += 1
    memory_docs = (
        selected.get("selected_memory_docs", []) if isinstance(selected, dict) else []
    )
    metrics = (
        trace.get("tool_execution_summary", {}) if isinstance(trace, dict) else {}
    )
    answer = str(result.get("final_answer", ""))
    return {
        "conversation_id": result.get("conversation_id") or trace.get("conversation_id"),
        "status": result.get("status") or trace.get("status", "unknown"),
        "final_answer": answer,
        "answer_excerpt": _shorten(answer, 240),
        "agent_state_phase": state.get("phase", "unavailable") if isinstance(state, dict) else "unavailable",
        "llm_call_count": trace.get("llm_call_count", 0) if isinstance(trace, dict) else 0,
        "tool_rounds_used": trace.get("tool_rounds_used", 0) if isinstance(trace, dict) else 0,
        "tool_calls": tools,
        "tool_successes": tool_statuses.get("success", 0),
        "tool_errors": tool_statuses.get("error", 0),
        "selected_memory_count": len(memory_docs) if isinstance(memory_docs, list) else 0,
        "selected_memory_ids": [
            item.get("memory_id")
            for item in memory_docs
            if isinstance(item, dict) and item.get("memory_id")
        ],
        "cache_hits": metrics.get("cache_hits", 0) if isinstance(metrics, dict) else 0,
        "retry_count": metrics.get("retry_count", 0) if isinstance(metrics, dict) else 0,
        "module_call_counts": dict(module_counts),
        "module_status_counts": {
            module: dict(counts)
            for module, counts in sorted(module_status_counts.items())
        },
        "elapsed_ms": result.get("elapsed_ms"),
        "output_dir": str(task_dir),
    }



def _looks_like_continue_request(text: str) -> bool:
    lowered = text.lower()
    markers = ("continue", "resume", "\u7ee7\u7eed", "\u63a5\u7740", "\u6062\u590d")
    return any(marker in lowered or marker in text for marker in markers)


def _task_episode_id(task: dict[str, Any]) -> str | None:
    task_dir = Path(task.get("output_dir", ""))
    trace = _read_json_if_present(task_dir / "trace.json", {})
    episode = trace.get("episode_save") if isinstance(trace, dict) else None
    if isinstance(episode, dict) and isinstance(episode.get("episode_id"), str):
        return episode["episode_id"]
    return None

class InteractiveAgentSession:
    def __init__(
        self,
        args: argparse.Namespace,
        runner: Callable[..., dict[str, Any]] = run_agent,
        stdout: Any = None,
        stderr: Any = None,
    ) -> None:
        self.args = args
        self.runner = runner
        self.stdout = stdout or sys.stdout
        self.stderr = stderr or sys.stderr
        self.created_at = _now_iso()
        self.session_dir = self._create_session_dir(Path(args.outdir))
        self.conversation_id = f"{self.args.conversation_prefix}_{_now_stamp()}_{os.getpid()}"
        self.conversation_turns: list[dict[str, Any]] = []
        self.tasks: list[dict[str, Any]] = []
        self.command_errors = 0
        self._write_initial_files()

    @staticmethod
    def _create_session_dir(base: Path) -> Path:
        session_dir = base / f"session_{_now_stamp()}_{os.getpid()}"
        session_dir.mkdir(parents=True, exist_ok=False)
        return session_dir

    @property
    def events_path(self) -> Path:
        return self.session_dir / "events.jsonl"

    @property
    def transcript_path(self) -> Path:
        return self.session_dir / "transcript.md"

    def _write_initial_files(self) -> None:
        write_json(
            {
                "created_at": self.created_at,
                "project_root": str(PROJECT_ROOT),
                "python": sys.executable,
                "tools_config": self.args.tools_config,
                "memory_config": self.args.memory_config,
                "model_config": self.args.model_config,
                "system_prompt": self.args.system_prompt,
                "conversation_id": self.conversation_id,
                "toolset": self.args.toolset,
                "memory_injection_mode": self.args.memory_injection_mode,
                "save_memory": self.args.save_memory,
                "selected_memory_ids": list(self.args.selected_memory_ids),
                "use_global_memory": bool(self.args.use_global_memory),
                "max_turns": self.args.max_turns,
                "llm_mode": self.args.llm_mode,
                "offline_env": {name: os.environ.get(name) for name in OFFLINE_ENV},
            },
            self.session_dir / "session_config.json",
        )
        write_text(
            "# Full Pipeline CLI Transcript\n\n"
            f"- created_at: {self.created_at}\n"
            f"- llm_mode: {self.args.llm_mode}\n"
            f"- toolset: {self.args.toolset}\n\n",
            self.transcript_path,
        )
        self._write_summary()

    def _append_transcript(self, text: str) -> None:
        with self.transcript_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(text.rstrip() + "\n")

    def _write_summary(self, interrupted: bool = False) -> None:
        counts = Counter(task.get("status", "unknown") for task in self.tasks)
        write_json(
            {
                "created_at": self.created_at,
                "updated_at": _now_iso(),
                "session_dir": str(self.session_dir),
                "conversation_id": self.conversation_id,
                "conversation_turn_count": len(self.conversation_turns),
                "task_count": len(self.tasks),
                "status_counts": dict(counts),
                "command_error_count": self.command_errors,
                "interrupted": interrupted,
                "tasks": self.tasks,
            },
            self.session_dir / "session_summary.json",
        )

    def _conversation_id(self, task_index: int) -> str:
        return f"{self.args.conversation_prefix}_{_now_stamp()}_{task_index:03d}"

    def _new_task_dir(self) -> tuple[int, Path]:
        index = len(self.tasks) + 1
        task_dir = self.session_dir / f"task_{index:03d}"
        task_dir.mkdir(parents=False, exist_ok=False)
        return index, task_dir

    def _execute(
        self,
        index: int,
        task_dir: Path,
        input_path: Path,
        source: str,
        display_input: str,
    ) -> dict[str, Any]:
        started = perf_counter()
        append_jsonl(
            {
                "type": "task_started",
                "time": _now_iso(),
                "task_index": index,
                "source": source,
                "input_path": str(input_path),
                "display_input": display_input,
            },
            self.events_path,
        )
        print(f"\n[task {index:03d}] running full B1-B5 pipeline...", file=self.stdout, flush=True)
        try:
            result = self.runner(
                str(input_path),
                self.args.tools_config,
                self.args.memory_config,
                self.args.model_config,
                str(task_dir),
                self.args.llm_mode,
            )
            if not isinstance(result, dict):
                raise TypeError("B1 run_agent must return an object")
            summary = collect_task_summary(result, task_dir)
            summary.update(
                {
                    "task_index": index,
                    "source": source,
                    "input_path": str(input_path),
                    "display_input": display_input,
                    "cli_elapsed_ms": round((perf_counter() - started) * 1000, 3),
                    "error": None,
                }
            )
        except Exception as exc:
            summary = {
                "task_index": index,
                "source": source,
                "input_path": str(input_path),
                "display_input": display_input,
                "conversation_id": None,
                "status": "exception",
                "final_answer": "",
                "answer_excerpt": "",
                "agent_state_phase": "unavailable",
                "llm_call_count": 0,
                "tool_rounds_used": 0,
                "tool_calls": [],
                "tool_successes": 0,
                "tool_errors": 0,
                "selected_memory_count": 0,
                "selected_memory_ids": [],
                "cache_hits": 0,
                "retry_count": 0,
                "module_call_counts": {},
                "module_status_counts": {},
                "elapsed_ms": None,
                "cli_elapsed_ms": round((perf_counter() - started) * 1000, 3),
                "output_dir": str(task_dir),
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        write_json(summary, task_dir / "cli_task_summary.json")
        self.tasks.append(summary)
        append_jsonl(
            {
                "type": "task_finished",
                "time": _now_iso(),
                "task_index": index,
                "status": summary["status"],
                "summary_path": str(task_dir / "cli_task_summary.json"),
                "error": summary.get("error"),
            },
            self.events_path,
        )
        self._append_transcript(
            f"\n## Task {index:03d}\n\n"
            f"**input**\n\n{display_input}\n\n"
            f"**status**: `{summary['status']}`\n\n"
            f"**assistant**\n\n{summary.get('final_answer') or ''}\n\n"
            f"**artifacts**: `{task_dir}`\n"
        )
        self._write_summary()
        self._print_task(summary)
        return summary

    def run_text(self, text: str) -> dict[str, Any]:
        index, task_dir = self._new_task_dir()
        clean_text = text.strip()
        self.conversation_turns.append(
            {
                "turn_id": len(self.conversation_turns) + 1,
                "role": "user",
                "content": clean_text,
            }
        )
        if _is_recent_tasks_query(clean_text):
            answer = _format_recent_episode_tasks(self.args.memory_config, self.conversation_id) or _format_recent_tasks(self.tasks)
            task_dir.mkdir(parents=True, exist_ok=True)
            write_json(
                {
                    "execution_mode": "cli_local",
                    "conversation_id": self.conversation_id,
                    "user_input": clean_text,
                    "display_user_input": clean_text,
                },
                task_dir / "runtime_input.json",
            )
            write_text(answer + "\n", task_dir / "final_answer.md")
            write_json([], task_dir / "messages.json")
            write_json([], task_dir / "messages_full.jsonl")
            write_json(
                {
                    "conversation_id": self.conversation_id,
                    "execution_mode": "cli_local",
                    "status": SUCCESS_STATUS,
                    "final_answer_path": "final_answer.md",
                    "memory_save": {"requested": self.args.save_memory, "status": "not_attempted", "reason": "cli_local"},
                    "episode_save": {"status": "not_attempted", "reason": "cli_local"},
                    "module_calls": [
                        {
                            "module": "B5",
                            "action": "load_recent_episodes",
                            "status": "success" if answer.startswith("B5 episode ") else "fallback",
                        }
                    ],
                    "tool_execution_summary": {"total_calls": 0, "successes": 0, "failures": 0, "cache_hits": 0, "retry_count": 0},
                },
                task_dir / "trace.json",
            )
            summary = collect_task_summary({"status": SUCCESS_STATUS, "final_answer": answer}, task_dir)
            summary.update(
                {
                    "task_index": index,
                    "source": "cli_local_recent_tasks",
                    "input_path": str(task_dir / "runtime_input.json"),
                    "display_input": clean_text,
                    "conversation_id": self.conversation_id,
                    "cli_elapsed_ms": 0.0,
                    "output_dir": str(task_dir),
                    "error": None,
                }
            )
            write_json(summary, task_dir / "cli_task_summary.json")
            self.tasks.append(summary)
            self._append_transcript(
                f"\n## Task {index:03d}\n\n"
                f"**input**\n\n{clean_text}\n\n"
                f"**status**: `{summary['status']}`\n\n"
                f"**assistant**\n\n{answer}\n\n"
                f"**artifacts**: `{task_dir}`\n"
            )
            self._write_summary()
            self._print_task(summary)
            return summary
        runtime_text = _with_recent_context(clean_text, self.tasks)
        payload = build_runtime_payload(
            self.args,
            runtime_text,
            self.conversation_id,
            None,
        )
        payload["display_user_input"] = clean_text
        payload["episode_task_id"] = f"{self.conversation_id}_task_{index:03d}"
        if self.tasks and self.tasks[-1].get("status") != SUCCESS_STATUS and _looks_like_continue_request(clean_text):
            episode_id = _task_episode_id(self.tasks[-1])
            if episode_id:
                payload["resume_episode_id"] = episode_id
        input_path = task_dir / "runtime_input.json"
        write_json(payload, input_path)
        summary = self._execute(index, task_dir, input_path, "interactive_text", clean_text)
        if summary.get("status") == "exception":
            self.conversation_turns.pop()
        return summary

    def run_runtime_file(self, raw_path: str) -> dict[str, Any]:
        source_path = Path(raw_path).expanduser()
        if not source_path.is_absolute():
            source_path = Path.cwd() / source_path
        source_path = source_path.resolve()
        payload = read_json(source_path)
        if not isinstance(payload, dict):
            raise ValueError("runtime input must contain an object")
        index, task_dir = self._new_task_dir()
        write_json(payload, task_dir / "runtime_input.json")
        write_json(
            {
                "source_input_path": str(source_path),
                "execution_input_path": str(source_path),
                "note": "B1 executes the source file so its relative paths keep their original meaning.",
            },
            task_dir / "runtime_input_source.json",
        )
        return self._execute(
            index,
            task_dir,
            source_path,
            "runtime_file",
            f":run {source_path}",
        )

    def _print_task(self, task: dict[str, Any]) -> None:
        if task.get("final_answer"):
            print("\nassistant", file=self.stdout)
            print(task["final_answer"], file=self.stdout)
        if task.get("error"):
            error = task["error"]
            print(
                f"\nerror: {error.get('type')}: {error.get('message')}",
                file=self.stderr,
            )
        print(
            "\n"
            f"[task {task['task_index']:03d}] status={task['status']} "
            f"phase={task['agent_state_phase']} llm={task['llm_call_count']} "
            f"tools={len(task['tool_calls'])} "
            f"tool_ok={task['tool_successes']} tool_error={task['tool_errors']} "
            f"memory={task['selected_memory_count']} cache_hits={task['cache_hits']} "
            f"retries={task['retry_count']}\n"
            f"artifacts: {task['output_dir']}",
            file=self.stdout,
            flush=True,
        )
        module_parts = []
        for module, counts in task.get("module_status_counts", {}).items():
            statuses = ",".join(
                f"{status}:{count}" for status, count in sorted(counts.items())
            )
            module_parts.append(f"{module}[{statuses}]")
        print(
            "modules: " + (" ".join(module_parts) if module_parts else "unavailable"),
            file=self.stdout,
            flush=True,
        )

    def print_header(self) -> None:
        print("B1-B5 interactive Agent CLI", file=self.stdout)
        print(f"project: {PROJECT_ROOT}", file=self.stdout)
        print(f"model:   {self.args.model_config}", file=self.stdout)
        print(f"tools:   {self.args.toolset}", file=self.stdout)
        print(f"memory:  {self.args.memory_injection_mode} / save={self.args.save_memory}", file=self.stdout)
        print(f"outputs: {self.session_dir}", file=self.stdout)
        print("commands: :help  :config  :run <json>  :history  :show <n> <view>  :quit", file=self.stdout)
        if self.args.llm_mode == "mock":
            print("warning: mock mode is not valid real-model acceptance evidence", file=self.stderr)
        print(file=self.stdout, flush=True)

    def print_help(self) -> None:
        print(
            "\n".join(
                [
                    "Enter natural-language text to continue this CLI conversation through the full B1-B5 pipeline.",
                    ":run <runtime.json>          run an existing B1 input without rewriting it",
                    ":history                     list task status and artifact directories",
                    ":show <n> answer             show the full answer",
                    ":show <n> state              show AgentState and transitions",
                    ":show <n> tools              show tool calls and ToolMessage status",
                    ":show <n> memory             show selected memory and injection decisions",
                    ":show <n> metrics            show execution metrics",
                    ":config                      show effective CLI configuration",
                    ":quit                        save and exit",
                ]
            ),
            file=self.stdout,
        )

    def print_config(self) -> None:
        config = read_json(self.session_dir / "session_config.json")
        print(json.dumps(config, ensure_ascii=False, indent=2), file=self.stdout)

    def print_history(self) -> None:
        if not self.tasks:
            print("No tasks have run.", file=self.stdout)
            return
        for task in self.tasks:
            print(
                f"{task['task_index']:03d}  {task['status']:<14} "
                f"{_shorten(task.get('answer_excerpt', ''), 72)}  {task['output_dir']}",
                file=self.stdout,
            )

    def show_task(self, index: int, view: str) -> None:
        if index < 1 or index > len(self.tasks):
            raise ValueError(f"task index does not exist: {index}")
        task = self.tasks[index - 1]
        task_dir = Path(task["output_dir"])
        if view == "answer":
            print(task.get("final_answer", ""), file=self.stdout)
            return
        if view == "state":
            state = _read_json_if_present(task_dir / "agent_state_final.json", {})
            trace = _read_json_if_present(task_dir / "trace.json", {})
            payload = {
                "agent_state": state,
                "state_history": trace.get("state_history", []) if isinstance(trace, dict) else [],
            }
        elif view == "tools":
            payload = task.get("tool_calls", [])
        elif view == "memory":
            trace = _read_json_if_present(task_dir / "trace.json", {})
            payload = {
                "selected": _read_json_if_present(task_dir / "selected_memory.json", {}),
                "injection_decisions": _read_jsonl_if_present(
                    task_dir / "memory_injection_decisions.jsonl"
                ),
                "memory_save": trace.get("memory_save") if isinstance(trace, dict) else None,
                "episode_save": trace.get("episode_save") if isinstance(trace, dict) else None,
                "tools_schema_path": trace.get("tools_schema_path") if isinstance(trace, dict) else None,
                "tools_schema_summary": trace.get("tools_schema_summary") if isinstance(trace, dict) else None,
            }
        elif view == "metrics":
            payload = {
                key: task.get(key)
                for key in (
                    "status",
                    "agent_state_phase",
                    "llm_call_count",
                    "tool_rounds_used",
                    "tool_successes",
                    "tool_errors",
                    "selected_memory_count",
                    "cache_hits",
                    "retry_count",
                    "module_call_counts",
                    "module_status_counts",
                    "elapsed_ms",
                    "cli_elapsed_ms",
                )
            }
        else:
            raise ValueError("view must be answer, state, tools, memory, or metrics")
        print(json.dumps(payload, ensure_ascii=False, indent=2), file=self.stdout)

    def command_error(self, message: str) -> None:
        self.command_errors += 1
        append_jsonl(
            {"type": "command_error", "time": _now_iso(), "message": message},
            self.events_path,
        )
        self._write_summary()
        print(f"command error: {message}", file=self.stderr, flush=True)

    def finish(self, interrupted: bool = False) -> int:
        self._write_summary(interrupted=interrupted)
        print(f"session saved to {self.session_dir}", file=self.stdout, flush=True)
        if interrupted:
            return 130
        has_failed_task = any(task.get("status") != SUCCESS_STATUS for task in self.tasks)
        return 2 if has_failed_task or self.command_errors else 0


def _strip_optional_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1]
    return text


def run_interactive(
    session: InteractiveAgentSession,
    input_func: Callable[[str], str] = input,
) -> int:
    session.print_header()
    if session.args.once_file is not None:
        once_path = Path(session.args.once_file).expanduser()
        if not once_path.is_absolute():
            once_path = Path.cwd() / once_path
        session.run_text(read_text(once_path))
        return session.finish()
    if session.args.once is not None:
        session.run_text(session.args.once)
        return session.finish()
    prompt = "user> " if sys.stdin.isatty() else ""
    while True:
        try:
            text = input_func(prompt).strip()
            if not text:
                continue
            if text in {":quit", ":q", "quit", "exit"}:
                return session.finish()
            if text == ":help":
                session.print_help()
                continue
            if text == ":config":
                session.print_config()
                continue
            if text == ":history":
                session.print_history()
                continue
            if text.startswith(":run"):
                raw_path = _strip_optional_quotes(text[len(":run") :])
                if not raw_path:
                    raise ValueError(":run requires a runtime JSON path")
                session.run_runtime_file(raw_path)
                continue
            if text.startswith(":show"):
                parts = text.split()
                if len(parts) != 3:
                    raise ValueError(":show requires a task number and a view")
                session.show_task(int(parts[1]), parts[2])
                continue
            if text.startswith(":"):
                raise ValueError(f"unknown command: {text.split()[0]}")
            session.run_text(text)
        except EOFError:
            return session.finish()
        except KeyboardInterrupt:
            print(file=session.stdout)
            return session.finish(interrupted=True)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            session.command_error(str(exc))


def main(argv: list[str] | None = None) -> int:
    args = _resolve_paths(build_parser().parse_args(argv))
    for name in OFFLINE_ENV:
        os.environ.setdefault(name, "1")
    try:
        validate_startup(args)
        session = InteractiveAgentSession(args)
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return run_interactive(session)


if __name__ == "__main__":
    raise SystemExit(main())
