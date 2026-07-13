from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from b1_batch_runner import run_batch
from common.io_utils import read_json, write_json, write_jsonl
from common.path_utils import resolve_cli_path


PUBLIC_CASE_FILES = (
    "public_derived/locomo_cases.jsonl",
    "public_derived/hotpotqa_cases.jsonl",
    "public_derived/mgsm_cases.jsonl",
    "public_derived/tatoeba_cases.jsonl",
)
FIXTURE_CASE_FILES = (
    "fixtures/checkpoint_cases.jsonl",
    "fixtures/invalid_input_cases.jsonl",
    "fixtures/prompt_error_cases.jsonl",
)
ASSET_HINT_KEYS = ("primary_file", "search_root", "context_json", "reference")
ABLATION_PROFILES = {
    "enhanced",
    "stateless",
    "no_compaction",
    "no_checkpoint",
    "static_prompt",
    "no_replan_degrade",
}
EVALUATION_VERSION = "2.0"
EVIDENCE_SCORING_METHODS = {
    "answer_and_evidence",
    "answer_and_supporting_fact_match",
    "per_turn_answer_and_evidence",
}
EVIDENCE_FACT_MATCH_THRESHOLD = 0.8


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number} must contain an object")
        records.append(record)
    return records


def _load_case_index(benchmark_root: Path) -> tuple[dict[str, dict], set[str]]:
    index: dict[str, dict] = {}
    fixture_ids: set[str] = set()
    for relative_path in PUBLIC_CASE_FILES + FIXTURE_CASE_FILES:
        is_fixture = relative_path.startswith("fixtures/")
        for case in _read_jsonl(benchmark_root / relative_path):
            case_id = case.get("case_id")
            if not isinstance(case_id, str) or not case_id:
                raise ValueError(f"case in {relative_path} is missing case_id")
            if case_id in index:
                raise ValueError(f"duplicate benchmark case_id: {case_id}")
            index[case_id] = case
            if is_fixture:
                fixture_ids.add(case_id)
    return index, fixture_ids


def _selected_case_ids(
    benchmark_root: Path,
    case_index: dict[str, dict],
    split: str | None,
    requested_ids: list[str] | None,
    limit: int | None,
) -> list[str]:
    if requested_ids:
        selected = list(requested_ids)
    else:
        if split not in {"development", "acceptance"}:
            raise ValueError("split must be development or acceptance when case_id is omitted")
        split_path = benchmark_root / "splits" / f"{split}_ids.json"
        selected = read_json(split_path)
        if not isinstance(selected, list) or not all(isinstance(item, str) for item in selected):
            raise ValueError(f"invalid split file: {split_path}")
    if len(selected) != len(set(selected)):
        raise ValueError("selected benchmark case IDs contain duplicates")
    missing = [case_id for case_id in selected if case_id not in case_index]
    if missing:
        raise ValueError(f"benchmark cases not found: {', '.join(missing)}")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    return selected


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint_asset(path: Path) -> str:
    if path.is_file():
        return _sha256_file(path)
    if path.is_dir():
        digest = hashlib.sha256()
        for child in sorted(item for item in path.rglob("*") if item.is_file()):
            digest.update(child.relative_to(path).as_posix().encode("utf-8"))
            digest.update(_sha256_file(child).encode("ascii"))
        return digest.hexdigest()
    return "missing"


def _asset_fingerprints(assets: dict, data_root: Path) -> dict[str, str]:
    fingerprints: dict[str, str] = {}
    for key, value in sorted(assets.items()):
        values = value if isinstance(value, list) else [value]
        for index, raw_path in enumerate(values):
            if not isinstance(raw_path, str):
                continue
            path = (data_root / raw_path).resolve()
            fingerprint_key = key if not isinstance(value, list) else f"{key}[{index}]"
            fingerprints[fingerprint_key] = _fingerprint_asset(path)
    return fingerprints


def _asset_hint(assets: dict) -> str:
    lines = ["Available local execution assets (paths are relative to the configured data root):"]
    for key in ASSET_HINT_KEYS:
        value = assets.get(key)
        if isinstance(value, str):
            lines.append(f"- {key}: {value}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _runtime_from_case(
    case: dict,
    benchmark_root: Path,
    system_prompt: Path,
    max_turns: int,
    compaction_mode: str,
    ablation_profile: str = "enhanced",
) -> dict:
    if ablation_profile not in ABLATION_PROFILES:
        raise ValueError(f"unknown ablation profile: {ablation_profile}")
    if ablation_profile == "no_compaction":
        compaction_mode = "off"
    turns = []
    for raw_turn in case.get("conversation_turns", []):
        turns.append(
            {
                "turn_id": raw_turn.get("turn_id"),
                "role": "user",
                "content": raw_turn.get("content"),
            }
        )
    if not turns:
        raise ValueError(f"case {case.get('case_id')} has no conversation turns")
    assets = case.get("execution_assets", {})
    if not isinstance(assets, dict):
        assets = {}
    hint = _asset_hint(assets)
    if hint:
        for turn in turns:
            turn["content"] = turn["content"].rstrip() + "\n\n" + hint
    runtime = {
        "execution_mode": "integrated",
        "conversation_id": f"benchmark-{case['case_id']}",
        "conversation_turns": turns,
        "system_prompt_path": str(system_prompt),
        "system_prompt_variant": case.get("system_prompt_variant", "default"),
        "prompt_operations": case.get("prompt_operations", []),
        "execution_assets": assets,
        "asset_fingerprints": _asset_fingerprints(assets, benchmark_root.parent),
        "toolset": "basic_tools",
        "max_turns": max_turns,
        "max_total_llm_calls": max(8, len(turns) * (max_turns + 2)),
        "max_total_tool_calls": max(8, len(turns) * max_turns * 8),
        "on_user_turn_error": "stop",
        "save_memory": "none",
        "enable_agent_state": True,
        "enable_checkpoint": ablation_profile != "no_checkpoint",
        "selected_memory_ids": [],
        "use_global_memory": False,
        "tool_execution": {
            "schema_mode": "manual",
            "enable_cache": True,
            "enable_retry": True,
            "max_attempts": 2,
        },
        "ablation": {
            "conversation_history": ablation_profile != "stateless",
            "prompt_dynamic": ablation_profile != "static_prompt",
            "retry_replan": ablation_profile != "no_replan_degrade",
            "replan": ablation_profile != "no_replan_degrade",
        },
        "retry_policy": {
            "max_attempts_per_tool": 1,
            "replan_on_tool_error": ablation_profile != "no_replan_degrade",
            "degrade_on_failure": ablation_profile != "no_replan_degrade",
        },
    }
    if compaction_mode == "off":
        runtime["history_compaction"] = {"enabled": False}
    else:
        runtime["history_compaction"] = {
            "enabled": True,
            "trigger_chars": 12_000,
            "target_chars": 4_000,
            "preserve_recent_turns": 2,
            "mode": compaction_mode,
            "fallback": "deterministic",
        }
    return runtime


def _normalized(text: Any) -> str:
    return "".join(re.findall(r"[a-z0-9\u4e00-\u9fff]+", str(text).lower()))


def _tokens(text: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", str(text).lower()))


def _candidate_score(answer: str, expected: Any) -> float:
    candidates = expected if isinstance(expected, list) else [expected]
    best = 0.0
    normalized_answer = _normalized(answer)
    answer_tokens = _tokens(answer)
    for candidate in candidates:
        normalized_candidate = _normalized(candidate)
        if normalized_candidate and normalized_candidate in normalized_answer:
            best = max(best, 1.0)
            continue
        candidate_tokens = _tokens(candidate)
        if candidate_tokens:
            best = max(best, len(answer_tokens & candidate_tokens) / len(candidate_tokens))
    return best


def _number(text: str) -> float | None:
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def _json_value(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return None


def _fact_recall(answer: str, facts: list[Any]) -> float:
    if not facts:
        return 1.0
    return sum(_candidate_score(answer, fact) >= 0.5 for fact in facts) / len(facts)


def _flatten_evidence(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(filter(None, (_flatten_evidence(item) for item in value)))
    if isinstance(value, dict):
        return "\n".join(
            filter(
                None,
                (
                    _flatten_evidence(item)
                    for key, item in value.items()
                    if key not in {"error", "latency_ms"}
                ),
            )
        )
    return str(value)


def _source_paths(value: Any) -> list[str]:
    paths: list[str] = []
    if isinstance(value, list):
        for item in value:
            paths.extend(_source_paths(item))
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in {"source", "path"} and isinstance(item, str):
                paths.append(item)
            else:
                paths.extend(_source_paths(item))
    return paths


def _evidence_units(output: Any) -> list[str]:
    if isinstance(output, dict):
        content = output.get("content")
        if isinstance(content, str) and content.strip():
            return [content]
        results = output.get("results")
        if isinstance(results, list):
            snippets = [
                item.get("snippet")
                for item in results
                if isinstance(item, dict)
                and isinstance(item.get("snippet"), str)
                and item["snippet"].strip()
            ]
            if snippets:
                return snippets
    flattened = _flatten_evidence(output)
    return [flattened] if flattened.strip() else []


def _tool_observations(result: dict | None) -> list[dict[str, Any]]:
    if not isinstance(result, dict):
        return []
    observations: list[dict[str, Any]] = []
    for turn in result.get("turns", []):
        if not isinstance(turn, dict):
            continue
        turn_id = turn.get("user_turn_id")
        for message in turn.get("tool_messages", []):
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            payload = _json_value(content) if isinstance(content, str) else content
            payload = payload if isinstance(payload, dict) else {}
            status = message.get("status", payload.get("status"))
            if status != "success":
                continue
            name = message.get("name") or payload.get("skill_name")
            if not isinstance(name, str) or not name:
                continue
            arguments = payload.get("input") if isinstance(payload.get("input"), dict) else {}
            output = payload.get("output", content)
            signature = json.dumps(
                {"name": name, "args": arguments},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            observations.append(
                {
                    "user_turn_id": turn_id,
                    "name": name,
                    "arguments": arguments,
                    "evidence_text": _flatten_evidence(output),
                    "evidence_units": _evidence_units(output),
                    "source_paths": sorted(set(_source_paths(output))),
                    "signature": signature,
                }
            )
    return observations


def _case_turn_expectations(case: dict) -> list[dict[str, Any]]:
    expected = case.get("expected", {})
    raw = expected.get("turn_expectations", []) if isinstance(expected, dict) else []
    expectations = [item for item in raw if isinstance(item, dict)]
    if expectations:
        return expectations
    return [
        {
            "turn_id": 1,
            "answer": expected.get("answer") if isinstance(expected, dict) else None,
            "required_facts": expected.get("required_facts", []) if isinstance(expected, dict) else [],
        }
    ]


def _minimum_required_fact_count(case: dict, expectation: dict, fact_count: int) -> int:
    if fact_count <= 0:
        return 0
    configured = expectation.get("minimum_evidence_facts")
    if configured is None:
        configured = case.get("scoring", {}).get("minimum_evidence_facts")
    if isinstance(configured, int) and not isinstance(configured, bool):
        return max(1, min(fact_count, configured))
    provenance = case.get("provenance", {})
    if (
        case.get("source", {}).get("dataset") == "HotpotQA"
        and isinstance(provenance, dict)
        and provenance.get("original_type") == "comparison"
    ):
        return fact_count
    return 1


def _evidence_metrics(case: dict, result: dict | None) -> dict[str, Any]:
    observations = _tool_observations(result)
    evidence_by_turn: dict[str, list[str]] = defaultdict(list)
    for observation in observations:
        evidence_by_turn[str(observation.get("user_turn_id"))].extend(
            observation["evidence_units"]
        )
    all_evidence_units = [
        unit
        for observation in observations
        for unit in observation["evidence_units"]
    ]

    per_turn: list[dict[str, Any]] = []
    total_required = 0
    total_matched = 0
    minimum_sufficient = True
    expectations = _case_turn_expectations(case)
    for index, expectation in enumerate(expectations):
        turn_id = expectation.get("turn_id", index + 1)
        facts = expectation.get("required_facts", [])
        facts = facts if isinstance(facts, list) else []
        turn_units = evidence_by_turn.get(str(turn_id), [])
        if not turn_units and len(expectations) == 1:
            turn_units = all_evidence_units
        matched = sum(
            any(
                _candidate_score(unit, fact) >= EVIDENCE_FACT_MATCH_THRESHOLD
                for unit in turn_units
            )
            for fact in facts
        )
        minimum_required = _minimum_required_fact_count(case, expectation, len(facts))
        sufficient = matched >= minimum_required
        total_required += len(facts)
        total_matched += matched
        minimum_sufficient = minimum_sufficient and sufficient
        per_turn.append(
            {
                "turn_id": turn_id,
                "required_fact_count": len(facts),
                "matched_fact_count": matched,
                "minimum_required_fact_count": minimum_required,
                "minimal_evidence_sufficient": sufficient,
                "full_evidence_recall": round(matched / len(facts), 6) if facts else None,
            }
        )

    expected_tools = case.get("expected", {}).get("expected_tools", [])
    expected_tools = expected_tools if isinstance(expected_tools, list) else []
    observed_tools = [observation["name"] for observation in observations]
    observed_tool_set = set(observed_tools)
    expected_tool_set = {name for name in expected_tools if isinstance(name, str)}
    expected_tool_coverage = (
        len(expected_tool_set & observed_tool_set) / len(expected_tool_set)
        if expected_tool_set
        else 1.0
    )
    if total_required == 0 and expected_tool_set:
        minimum_sufficient = expected_tool_set.issubset(observed_tool_set)

    seen_signatures: set[str] = set()
    duplicate_count = 0
    for observation in observations:
        signature = observation["signature"]
        if signature in seen_signatures:
            duplicate_count += 1
        else:
            seen_signatures.add(signature)

    return {
        "minimal_evidence_sufficient": minimum_sufficient,
        "required_fact_count": total_required,
        "matched_fact_count": total_matched,
        "full_evidence_recall": round(total_matched / total_required, 6) if total_required else None,
        "full_evidence_complete": total_matched == total_required if total_required else None,
        "per_turn": per_turn,
        "expected_tools": sorted(expected_tool_set),
        "observed_tools": sorted(observed_tool_set),
        "expected_tool_coverage": round(expected_tool_coverage, 6),
        "tool_call_count": len(observations),
        "duplicate_tool_call_count": duplicate_count,
        "evidence_source_paths": sorted(
            {
                path
                for observation in observations
                for path in observation.get("source_paths", [])
            }
        ),
    }


def score_case(case: dict, result: dict | None) -> dict:
    method = case.get("scoring", {}).get("method")
    threshold = float(case.get("scoring", {}).get("threshold", 1.0))
    if not result or result.get("status") not in {"success", "partial"}:
        return {"method": method, "score": 0.0, "threshold": threshold, "passed": False}
    turn_results = result.get("user_turn_results", [])
    answers = [str(item.get("answer", "")) for item in turn_results if isinstance(item, dict)]
    final_answer = str(result.get("final_answer", ""))
    expected = case.get("expected", {})

    if method in {"numeric_equivalence", "per_turn_numeric_equivalence"}:
        expectations = expected.get("turn_expectations", [])
        scores = []
        for index, expectation in enumerate(expectations):
            actual = _number(answers[index] if index < len(answers) else "")
            target = expectation.get("numeric_answer")
            tolerance = float(case.get("scoring", {}).get("tolerance", 0.001))
            scores.append(bool(actual is not None and target is not None and math.isclose(actual, float(target), abs_tol=tolerance)))
        score = sum(scores) / len(scores) if scores else 0.0
    elif method == "batch_candidate_set_match":
        parsed = _json_value(final_answer)
        expected_items = expected.get("answer", [])
        item_scores = []
        for index, item in enumerate(expected_items):
            actual = parsed[index].get("english", "") if isinstance(parsed, list) and index < len(parsed) and isinstance(parsed[index], dict) else ""
            item_scores.append(_candidate_score(actual, item.get("english_candidates", [])))
        score = sum(item_scores) / len(item_scores) if item_scores else 0.0
    elif method == "candidate_set_match_with_json_format":
        expectations = expected.get("turn_expectations", [])
        candidate_scores = [
            _candidate_score(answers[index] if index < len(answers) else "", item.get("answer", []))
            for index, item in enumerate(expectations)
        ]
        format_score = 1.0 if answers and _json_value(answers[-1]) is not None else 0.0
        score = (sum(candidate_scores) / len(candidate_scores) if candidate_scores else 0.0) * 0.8 + format_score * 0.2
    elif method == "fact_recall_against_reference":
        score = _fact_recall(final_answer, expected.get("required_facts", []))
    elif method in {"answer_and_evidence", "answer_and_supporting_fact_match"}:
        answer_score = _candidate_score(final_answer, expected.get("answer"))
        fact_score = _fact_recall(final_answer, expected.get("required_facts", []))
        score = (answer_score + fact_score) / 2
    elif method == "per_turn_answer_and_evidence":
        turn_scores = []
        for index, expectation in enumerate(expected.get("turn_expectations", [])):
            actual = answers[index] if index < len(answers) else ""
            turn_scores.append(
                (_candidate_score(actual, expectation.get("answer")) + _fact_recall(actual, expectation.get("required_facts", []))) / 2
            )
        score = sum(turn_scores) / len(turn_scores) if turn_scores else 0.0
    else:
        score = _candidate_score(final_answer, expected.get("answer"))
    score = round(float(score), 6)
    return {"method": method, "score": score, "threshold": threshold, "passed": score >= threshold}


def _answer_metrics(case: dict, result: dict | None, strict_score: dict) -> dict[str, Any]:
    method = case.get("scoring", {}).get("method")
    if not isinstance(result, dict) or result.get("status") not in {"success", "partial"}:
        return {
            "answer_score": 0.0,
            "answer_threshold": 1.0,
            "answer_correct": False,
            "per_turn": [],
        }
    if method not in EVIDENCE_SCORING_METHODS:
        return {
            "answer_score": strict_score["score"],
            "answer_threshold": strict_score["threshold"],
            "answer_correct": strict_score["passed"],
            "per_turn": [],
        }

    answers = [
        str(item.get("answer", ""))
        for item in result.get("user_turn_results", [])
        if isinstance(item, dict)
    ]
    final_answer = str(result.get("final_answer", ""))
    expectations = _case_turn_expectations(case)
    answer_threshold = float(case.get("scoring", {}).get("answer_threshold", 0.5))
    per_turn: list[dict[str, Any]] = []
    for index, expectation in enumerate(expectations):
        actual = answers[index] if index < len(answers) else final_answer
        answer_score = _candidate_score(actual, expectation.get("answer"))
        per_turn.append(
            {
                "turn_id": expectation.get("turn_id", index + 1),
                "answer_score": round(answer_score, 6),
                "answer_correct": answer_score >= answer_threshold,
            }
        )
    aggregate = sum(item["answer_score"] for item in per_turn) / len(per_turn) if per_turn else 0.0
    return {
        "answer_score": round(aggregate, 6),
        "answer_threshold": answer_threshold,
        "answer_correct": bool(per_turn) and all(item["answer_correct"] for item in per_turn),
        "per_turn": per_turn,
    }


def evaluate_case(case: dict, result: dict | None) -> dict[str, Any]:
    """Return primary task quality, advanced evidence diagnostics, and legacy score."""
    strict_score = score_case(case, result)
    answer = _answer_metrics(case, result, strict_score)
    evidence = _evidence_metrics(case, result)
    task_pass = bool(answer["answer_correct"] and evidence["minimal_evidence_sufficient"])
    return {
        "version": EVALUATION_VERSION,
        "primary": {
            "answer_score": answer["answer_score"],
            "answer_threshold": answer["answer_threshold"],
            "answer_correct": answer["answer_correct"],
            "minimal_evidence_sufficient": evidence["minimal_evidence_sufficient"],
            "task_pass": task_pass,
            "per_turn_answers": answer["per_turn"],
            "per_turn_evidence": evidence["per_turn"],
        },
        "advanced": {
            key: value
            for key, value in evidence.items()
            if key != "minimal_evidence_sufficient"
        },
        "strict": strict_score,
    }


def _task_metrics(task_report: dict | None) -> dict:
    if not task_report:
        return {}
    result = task_report.get("result")
    trace_path = result.get("trace_path") if isinstance(result, dict) else None
    if not isinstance(trace_path, str) or not Path(trace_path).exists():
        return {"elapsed_ms": task_report.get("elapsed_ms")}
    trace = read_json(trace_path)
    tool_summary = trace.get("tool_execution_summary", {})
    compaction = trace.get("history_compaction", {})
    return {
        "elapsed_ms": task_report.get("elapsed_ms"),
        "llm_call_count": trace.get("llm_call_count"),
        "tool_rounds_used": trace.get("tool_rounds_used"),
        "cache_hits": tool_summary.get("cache_hits"),
        "tool_retries": tool_summary.get("retries"),
        "full_chars": compaction.get("full_chars"),
        "model_chars": compaction.get("model_chars"),
        "summary_llm_call_count": compaction.get("summary_llm_call_count", 0),
    }


def run_benchmark(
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
    continue_on_error: bool = True,
    max_turns: int = 4,
    compaction_mode: str = "off",
    ablation_profile: str = "enhanced",
) -> dict:
    effective_compaction_mode = "off" if ablation_profile == "no_compaction" else compaction_mode
    benchmark_path = Path(benchmark_root).resolve()
    output_path = Path(outdir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    case_index, fixture_ids = _load_case_index(benchmark_path)
    selected_ids = _selected_case_ids(benchmark_path, case_index, split, case_ids, limit)
    public_ids = [case_id for case_id in selected_ids if case_id not in fixture_ids]
    selected_fixtures = [case_id for case_id in selected_ids if case_id in fixture_ids]

    tasks = [
        {
            "task_id": case_id,
            "runtime_input": _runtime_from_case(
                case_index[case_id],
                benchmark_path,
                Path(system_prompt).resolve(),
                max_turns,
                compaction_mode,
                ablation_profile,
            ),
        }
        for case_id in public_ids
    ]
    batch_payload = {
        "continue_on_error": continue_on_error,
        "defaults": {
            "tools_config": str(Path(tools_config).resolve()),
            "memory_config": str(Path(memory_config).resolve()),
            "model_config": str(Path(model_config).resolve()),
            "llm_mode": llm_mode,
        },
        "tasks": tasks,
    }
    batch_input_path = output_path / "benchmark_batch_input.json"
    write_json(batch_payload, batch_input_path)
    batch_report = run_batch(str(batch_input_path), str(output_path / "runs")) if tasks else {"tasks": [], "status": "success"}
    task_reports = {item["task_id"]: item for item in batch_report.get("tasks", [])}

    results: list[dict] = []
    for case_id in public_ids:
        case = case_index[case_id]
        task_report = task_reports.get(case_id)
        run_result = task_report.get("result") if task_report else None
        evaluation = evaluate_case(case, run_result)
        results.append(
            {
                "case_id": case_id,
                "dataset": case.get("source", {}).get("dataset"),
                "task_type": case.get("task_type"),
                "runtime_status": task_report.get("runtime_status") if task_report else "not_executed",
                "task_pass": evaluation["primary"]["task_pass"],
                "evaluation": evaluation,
                "score": evaluation["strict"],
                "metrics": _task_metrics(task_report),
                "output_dir": task_report.get("output_dir") if task_report else None,
                "error": task_report.get("error") if task_report else {"type": "NotExecuted"},
            }
        )
    for case_id in selected_fixtures:
        results.append(
            {
                "case_id": case_id,
                "dataset": "synthetic_fault_injection",
                "task_type": case_index[case_id].get("task_type"),
                "runtime_status": "fixture_harness_required",
                "task_pass": None,
                "evaluation": None,
                "score": None,
                "output_dir": None,
                "error": None,
            }
        )

    scored = [item for item in results if item["evaluation"] is not None]
    passed_count = sum(bool(item["task_pass"]) for item in scored)
    strict_passed_count = sum(item["score"]["passed"] for item in scored)
    evidence_scored = [
        item
        for item in scored
        if item["evaluation"]["advanced"]["required_fact_count"] > 0
    ]
    full_evidence_complete_count = sum(
        bool(item["evaluation"]["advanced"]["full_evidence_complete"])
        for item in evidence_scored
    )
    full_evidence_recalls = [
        item["evaluation"]["advanced"]["full_evidence_recall"]
        for item in evidence_scored
    ]
    by_dataset: dict[str, dict[str, int]] = defaultdict(
        lambda: {"count": 0, "passed": 0, "strict_passed": 0, "full_evidence_complete": 0}
    )
    for item in scored:
        key = str(item["dataset"])
        by_dataset[key]["count"] += 1
        by_dataset[key]["passed"] += int(bool(item["task_pass"]))
        by_dataset[key]["strict_passed"] += int(item["score"]["passed"])
        by_dataset[key]["full_evidence_complete"] += int(
            item["evaluation"]["advanced"]["full_evidence_complete"] is True
        )
    report = {
        "status": "success" if len(scored) == passed_count else "partial",
        "evaluation_version": EVALUATION_VERSION,
        "evaluation_gate": "primary.task_pass",
        "split": split,
        "selected_count": len(selected_ids),
        "public_executed_count": len(scored),
        "fixture_harness_count": len(selected_fixtures),
        "passed_count": passed_count,
        "failed_score_count": len(scored) - passed_count,
        "failed_task_count": len(scored) - passed_count,
        "pass_rate": round(passed_count / len(scored), 6) if scored else None,
        "strict_passed_count": strict_passed_count,
        "strict_failed_count": len(scored) - strict_passed_count,
        "strict_pass_rate": round(strict_passed_count / len(scored), 6) if scored else None,
        "advanced_summary": {
            "evidence_scored_case_count": len(evidence_scored),
            "full_evidence_complete_count": full_evidence_complete_count,
            "full_evidence_complete_rate": (
                round(full_evidence_complete_count / len(evidence_scored), 6)
                if evidence_scored
                else None
            ),
            "mean_full_evidence_recall": (
                round(sum(full_evidence_recalls) / len(full_evidence_recalls), 6)
                if full_evidence_recalls
                else None
            ),
            "duplicate_tool_call_count": sum(
                item["evaluation"]["advanced"]["duplicate_tool_call_count"]
                for item in scored
            ),
        },
        "compaction_mode": effective_compaction_mode,
        "ablation_profile": ablation_profile,
        "by_dataset": dict(by_dataset),
        "fixture_evidence": {
            "checkpoint": "tests/test_b1_compaction_checkpoint_v3.py",
            "invalid_input_and_prompt": "tests/test_b1_multiturn_prompt.py",
            "batch_failure_isolation": "tests/test_b1_batch_runner.py",
        },
        "batch_report_path": batch_report.get("batch_report_path"),
        "results_path": str(output_path / "benchmark_results.jsonl"),
        "results": results,
    }
    write_jsonl(results, output_path / "benchmark_results.jsonl")
    write_json(report, output_path / "benchmark_report.json")
    report["benchmark_report_path"] = str(output_path / "benchmark_report.json")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and score the frozen B1 advanced benchmark.")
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
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--compaction_mode", choices=["off", "deterministic", "llm"], default="off")
    parser.add_argument("--ablation_profile", choices=sorted(ABLATION_PROFILES), default="enhanced")
    parser.add_argument("--stop_on_error", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_benchmark(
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
            continue_on_error=not args.stop_on_error,
            max_turns=args.max_turns,
            compaction_mode=args.compaction_mode,
            ablation_profile=args.ablation_profile,
        )
        print(report["benchmark_report_path"])
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
