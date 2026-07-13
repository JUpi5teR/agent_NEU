from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
import uuid
from pathlib import Path
from time import perf_counter
from typing import Any

from common.path_utils import bootstrap_project_root


bootstrap_project_root()

from b3.context import ToolExecutionContext, is_cache_miss
from b3.schema import (
    build_auto_tool_schema,
    build_manual_tool_schema,
    build_schema_diff_report,
    load_registered_function,
)
from b3.validation import build_parameter_schema, validate_arguments
from common.io_utils import append_jsonl, read_json, read_yaml, write_json
from common.logging_utils import now_iso
from common.path_utils import resolve_cli_path, resolve_from_file
from common.schemas import make_skill_result, make_tool_message, normalize_tool_call
from skills.errors import SkillError, exception_to_error


def _load_tools_config(tools_config: str | Path) -> tuple[Path, dict[str, Any]]:
    config_path = Path(tools_config).resolve()
    config = read_yaml(config_path)
    if not isinstance(config, dict):
        raise ValueError("tools.yaml must contain an object")
    if not isinstance(config.get("tools"), dict) or not isinstance(config.get("toolsets"), dict):
        raise ValueError("tools.yaml must define tools and toolsets")
    if "settings" in config and not isinstance(config["settings"], dict):
        raise ValueError("tools.yaml settings must be an object")
    return config_path, config


def _resolve_toolset(config: dict[str, Any], toolset: str | None) -> tuple[str, list[str]]:
    selected = toolset or config.get("default_toolset")
    if not isinstance(selected, str) or selected not in config["toolsets"]:
        raise ValueError(f"toolset does not exist: {selected}")
    names = config["toolsets"][selected]
    if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
        raise ValueError(f"toolset {selected} must be a list of tool names")
    if len(set(names)) != len(names):
        raise ValueError(f"toolset {selected} contains duplicate tool names")
    missing = [name for name in names if name not in config["tools"]]
    if missing:
        raise ValueError(f"toolset references missing tools: {', '.join(missing)}")
    return selected, names


def _features(config: dict[str, Any]) -> dict[str, Any]:
    settings = config.get("settings", {})
    features = settings.get("features", {})
    if not isinstance(features, dict):
        raise ValueError("settings.features must be an object")
    return features


def _feature_enabled(config: dict[str, Any], name: str, default: bool = True) -> bool:
    value = _features(config).get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"feature switch must be boolean: {name}")
    return value


def _tool_enabled(config: dict[str, Any], name: str) -> bool:
    definition = config["tools"][name]
    enabled = definition.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"tool {name} enabled must be boolean")
    feature = definition.get("feature")
    if feature is not None:
        if not isinstance(feature, str) or not feature:
            raise ValueError(f"tool {name} feature must be a non-empty string")
        enabled = enabled and _feature_enabled(config, feature)
    return enabled


def _injected_parameter_names(config: dict[str, Any], definition: dict[str, Any]) -> set[str]:
    settings = config.get("settings", {})
    names = settings.get("injected_parameters", [])
    local_names = definition.get("injected_parameters", [])
    if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
        raise ValueError("settings.injected_parameters must be a list of names")
    if not isinstance(local_names, list) or not all(
        isinstance(name, str) and name for name in local_names
    ):
        raise ValueError("tool injected_parameters must be a list of names")
    return set(names) | set(local_names)


def _effective_schema_mode(config: dict[str, Any], schema_mode: str | None) -> str:
    selected = schema_mode or config.get("schema_mode", "manual")
    if selected not in {"manual", "auto"}:
        raise ValueError("schema_mode must be manual or auto")
    if selected == "auto" and not _feature_enabled(config, "auto_schema"):
        raise ValueError("auto schema generation is disabled by configuration")
    return selected


def get_tools_schema(
    tools_config: str,
    toolset: str,
    outdir: str | None = None,
    *,
    schema_mode: str | None = None,
) -> list[dict]:
    """Build manual or inspected OpenAI function schemas for one configured toolset.

    Existing callers may continue passing only tools_config, toolset, and outdir.
    """
    _, config = _load_tools_config(tools_config)
    selected, configured_names = _resolve_toolset(config, toolset)
    mode = _effective_schema_mode(config, schema_mode)
    enabled_names = [name for name in configured_names if _tool_enabled(config, name)]
    disabled_names = [name for name in configured_names if name not in enabled_names]
    definitions = config["tools"]
    injected_by_tool = {
        name: _injected_parameter_names(config, definitions[name]) for name in enabled_names
    }

    diff_reports = []
    for name in enabled_names:
        report = build_schema_diff_report(
            [name], definitions, injected_by_tool[name]
        )
        diff_reports.append(report)
    combined_diff = {
        "status": "success"
        if all(report["status"] == "success" for report in diff_reports)
        else "error",
        "toolset": selected,
        "tool_count": len(enabled_names),
        "compared_tool_count": sum(report["compared_tool_count"] for report in diff_reports),
        "compatible_tool_count": sum(report["compatible_tool_count"] for report in diff_reports),
        "structural_difference_count": sum(
            report["structural_difference_count"] for report in diff_reports
        ),
        "registration_errors": [
            error for report in diff_reports for error in report["registration_errors"]
        ],
        "tools": [tool for report in diff_reports for tool in report["tools"]],
    }
    if outdir:
        output_dir = Path(outdir)
        write_json(combined_diff, output_dir / "schema_diff_report.json")
    if mode == "auto" and combined_diff["registration_errors"]:
        first = combined_diff["registration_errors"][0]
        raise ValueError(f"auto schema registration failed for {first['tool']}: {first['message']}")

    schemas = []
    for name in enabled_names:
        definition = definitions[name]
        if mode == "manual":
            schema = build_manual_tool_schema(name, definition)
        else:
            schema, _ = build_auto_tool_schema(name, definition, injected_by_tool[name])
        schemas.append(schema)
    if outdir:
        output_dir = Path(outdir)
        write_json(schemas, output_dir / "tools_schema.json")
        write_json(
            {
                "status": "success",
                "toolset": selected,
                "schema_mode": mode,
                "tool_count": len(schemas),
                "tools": enabled_names,
                "disabled_tools": disabled_names,
            },
            output_dir / "tool_schema_report.json",
        )
    return schemas


def _error_result(
    name: str,
    args: dict[str, Any],
    exc: Exception,
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    return make_skill_result(
        name,
        "error",
        args,
        None,
        exception_to_error(exc),
        latency_ms,
    )


def _canonical_args_hash(args: dict[str, Any]) -> str:
    try:
        serialized = json.dumps(
            args,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise SkillError(
            "ARGUMENT_SERIALIZATION_ERROR",
            "tool arguments must be finite JSON values",
            category="validation",
        ) from exc
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def build_cache_key(
    conversation_id: str,
    tool_name: str,
    args: dict[str, Any],
    tool_version: str,
) -> str:
    """Build the poster-specified conversation/tool/args/version cache key."""
    return "|".join(
        (conversation_id, tool_name, tool_version, _canonical_args_hash(args))
    )


def _config_fingerprint(config: dict[str, Any]) -> str:
    serialized = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def get_execution_context_identity(
    tools_config: str,
    conversation_id: str,
    toolset: str | None = None,
    *,
    schema_mode: str | None = None,
) -> dict[str, Any]:
    """Return the exact B3 identity used to validate a restorable context."""
    _, config = _load_tools_config(tools_config)
    selected, allowed_tools = _resolve_toolset(config, toolset)
    mode = _effective_schema_mode(config, schema_mode)
    tool_versions: dict[str, str] = {}
    for name in allowed_tools:
        version = config["tools"][name].get("version", "1")
        if not isinstance(version, str) or not version:
            raise ValueError(f"tool {name} version must be a non-empty string")
        tool_versions[name] = version
    return {
        "conversation_id": conversation_id,
        "toolset": selected,
        "schema_mode": mode,
        "config_fingerprint": _config_fingerprint(config),
        "tool_versions": dict(sorted(tool_versions.items())),
    }


def _stable_missing_call_id(batch_id: str, index: int) -> str:
    digest = hashlib.sha256(f"{batch_id}:{index}".encode("utf-8")).hexdigest()[:16]
    return f"call_{digest}"


def _build_injected_kwargs(
    function: Any,
    args: dict[str, Any],
    settings: dict[str, Any],
    config_path: Path,
    output_dir: Path | None,
) -> dict[str, Any]:
    kwargs = dict(args)
    signature = inspect.signature(function)

    def inject(name: str, value: Any) -> None:
        if name in signature.parameters and value is not None:
            kwargs[name] = value

    data_root_setting = settings.get("data_root", "../data")
    if not isinstance(data_root_setting, str):
        raise ValueError("settings.data_root must be a string")
    inject("data_root", str(resolve_from_file(data_root_setting, config_path)))
    inject("output_dir", str(output_dir) if output_dir else None)

    limits = settings.get("limits", {})
    semantic = settings.get("semantic_search", {})
    python_settings = settings.get("python_executor", {})
    web_settings = settings.get("web_fetcher", {})
    for section_name, section in (
        ("limits", limits),
        ("semantic_search", semantic),
        ("python_executor", python_settings),
        ("web_fetcher", web_settings),
    ):
        if not isinstance(section, dict):
            raise ValueError(f"settings.{section_name} must be an object")
    inject("max_file_bytes", limits.get("max_file_bytes"))
    inject("max_files", limits.get("max_search_files"))
    inject("max_rows_limit", limits.get("max_table_rows"))
    model_path = semantic.get("model_path")
    if isinstance(model_path, str):
        inject("embedding_model_path", str(resolve_from_file(model_path, config_path)))
    for name in ("max_output_chars", "memory_limit_mb"):
        inject(name, python_settings.get(name))
    for name in (
        "allowed_domains",
        "allow_http",
        "max_response_bytes",
        "allowed_content_types",
        "max_redirects",
    ):
        inject(name, web_settings.get(name))
    return kwargs


def _validate_call_features(
    config: dict[str, Any],
    name: str,
    args: dict[str, Any],
) -> None:
    if name == "local_file_search" and args.get("mode", "keyword") in {"semantic", "hybrid"}:
        if not _feature_enabled(config, "semantic_search"):
            raise SkillError(
                "FEATURE_DISABLED",
                "semantic search is disabled by configuration",
                category="configuration",
            )


def _cache_policy_allows(definition: dict[str, Any]) -> bool:
    return (
        definition.get("cacheable") is True
        and definition.get("deterministic") is True
        and definition.get("read_only") is True
    )


def _new_execution_context(
    config: dict[str, Any],
    conversation_id: str,
) -> ToolExecutionContext:
    cache_settings = config.get("settings", {}).get("cache", {})
    if not isinstance(cache_settings, dict):
        raise ValueError("settings.cache must be an object")
    return ToolExecutionContext(
        conversation_id,
        cache_max_entries=cache_settings.get("max_entries", 128),
        cache_ttl_seconds=cache_settings.get("ttl_seconds", 300),
    )


def execute_tool_calls(
    tool_calls: list[dict],
    tools_config: str,
    toolset: str | None = None,
    outdir: str | None = None,
    *,
    conversation_id: str | None = None,
    execution_context: ToolExecutionContext | None = None,
    schema_mode: str | None = None,
    enable_cache: bool | None = None,
    enable_retry: bool | None = None,
    max_attempts: int | None = None,
    batch_id: str | None = None,
) -> list[dict]:
    """Validate and independently execute tool calls as ToolMessages.

    The first four parameters and returned ToolMessage shape remain compatible with
    the original B3 contract. Optional keyword arguments activate enhanced state.
    """
    config_path, config = _load_tools_config(tools_config)
    selected, allowed_tools = _resolve_toolset(config, toolset)
    mode = _effective_schema_mode(config, schema_mode)
    if not isinstance(tool_calls, list):
        raise ValueError("tool_calls must be a list")
    if conversation_id is not None and (not isinstance(conversation_id, str) or not conversation_id):
        raise ValueError("conversation_id must be a non-empty string")
    if batch_id is not None and (not isinstance(batch_id, str) or not batch_id):
        raise ValueError("batch_id must be a non-empty string")
    if (
        execution_context is not None
        and conversation_id is not None
        and execution_context.conversation_id != conversation_id
    ):
        raise ValueError("conversation_id does not match execution_context.conversation_id")
    effective_conversation_id = conversation_id or (
        execution_context.conversation_id if execution_context else "default"
    )
    context = execution_context or _new_execution_context(config, effective_conversation_id)
    tool_versions: dict[str, str] = {}
    for name in allowed_tools:
        version = config["tools"][name].get("version", "1")
        if not isinstance(version, str) or not version:
            raise ValueError(f"tool {name} version must be a non-empty string")
        tool_versions[name] = version
    context.bind_identity(
        toolset=selected,
        schema_mode=mode,
        config_fingerprint=_config_fingerprint(config),
        tool_versions=tool_versions,
    )
    if enable_cache is not None and not isinstance(enable_cache, bool):
        raise ValueError("enable_cache must be boolean or null")
    if enable_retry is not None and not isinstance(enable_retry, bool):
        raise ValueError("enable_retry must be boolean or null")
    cache_enabled = (
        _feature_enabled(config, "cache", False) if enable_cache is None else enable_cache
    )
    retry_enabled = (
        _feature_enabled(config, "retry", False) if enable_retry is None else enable_retry
    )
    retry_settings = config.get("settings", {}).get("retry", {})
    if not isinstance(retry_settings, dict):
        raise ValueError("settings.retry must be an object")
    configured_attempts = retry_settings.get("max_attempts", 2)
    effective_max_attempts = max_attempts if max_attempts is not None else configured_attempts
    if (
        not isinstance(effective_max_attempts, int)
        or isinstance(effective_max_attempts, bool)
        or not 1 <= effective_max_attempts <= 5
    ):
        raise ValueError("max_attempts must be an integer between 1 and 5")
    backoff_seconds = retry_settings.get("backoff_seconds", 0.0)
    if isinstance(backoff_seconds, bool) or not isinstance(backoff_seconds, (int, float)) or backoff_seconds < 0:
        raise ValueError("retry backoff_seconds must be non-negative")

    effective_batch_id = batch_id or f"batch_{uuid.uuid4().hex}"
    completed_messages = context.begin_batch(effective_batch_id)
    if completed_messages is not None:
        return completed_messages

    settings = config.get("settings", {})
    output_dir = Path(outdir) if outdir else None
    tool_messages: list[dict[str, Any]] = []
    log_records: list[dict[str, Any]] = []
    seen_call_ids: set[str] = set()
    for index, raw_call in enumerate(tool_calls):
        call_started = perf_counter()
        cache_hit = False
        cache_key: str | None = None
        attempts = 1
        allowed_attempts = 1
        prepared_call = raw_call
        if isinstance(raw_call, dict) and not raw_call.get("id"):
            prepared_call = dict(raw_call)
            prepared_call["id"] = _stable_missing_call_id(effective_batch_id, index)
        try:
            call = normalize_tool_call(prepared_call, index)
        except Exception as exc:
            call = {
                "id": _stable_missing_call_id(effective_batch_id, index),
                "name": "unknown",
                "args": {},
            }
            wrapped = SkillError(
                "INVALID_TOOL_CALL",
                str(exc),
                category="validation",
            )
            result = _error_result(call["name"], call["args"], wrapped)
        else:
            name = call["name"]
            args = call["args"]
            if call["id"] in seen_call_ids:
                result = _error_result(
                    name,
                    args,
                    SkillError(
                        "DUPLICATE_TOOL_CALL_ID",
                        f"duplicate tool_call_id in batch: {call['id']}",
                        category="validation",
                    ),
                )
            elif name not in allowed_tools or name not in config["tools"]:
                result = _error_result(
                    name,
                    args,
                    SkillError(
                        "TOOL_NOT_ALLOWED",
                        f"tool is not available in {selected}: {name}",
                        category="authorization",
                    ),
                )
            elif not _tool_enabled(config, name):
                result = _error_result(
                    name,
                    args,
                    SkillError(
                        "TOOL_DISABLED",
                        f"tool is disabled by configuration: {name}",
                        category="configuration",
                    ),
                )
            else:
                definition = config["tools"][name]
                try:
                    if mode == "manual":
                        parameter_schema = build_parameter_schema(definition)
                        function = load_registered_function(name, definition)
                    else:
                        automatic, function = build_auto_tool_schema(
                            name,
                            definition,
                            _injected_parameter_names(config, definition),
                        )
                        parameter_schema = automatic["function"]["parameters"]
                    validate_arguments(args, parameter_schema)
                    _validate_call_features(config, name, args)
                    kwargs = _build_injected_kwargs(
                        function, args, settings, config_path, output_dir
                    )
                    version = definition.get("version", "1")
                    if not isinstance(version, str) or not version:
                        raise ValueError(f"tool {name} version must be a non-empty string")
                    cache_allowed = cache_enabled and _cache_policy_allows(definition)
                    if cache_allowed:
                        cache_key = build_cache_key(
                            effective_conversation_id, name, args, version
                        )
                        cached = context.cache.get(cache_key)
                        if not is_cache_miss(cached):
                            result = cached
                            cache_hit = True
                            attempts = 0
                    if not cache_hit:
                        retry_allowed = (
                            retry_enabled
                            and definition.get("idempotent") is True
                            and definition.get("retry") is True
                        )
                        allowed_attempts = effective_max_attempts if retry_allowed else 1
                        result = {}
                        for attempt in range(1, allowed_attempts + 1):
                            attempts = attempt
                            attempt_started = perf_counter()
                            try:
                                output = function(**kwargs)
                                if not isinstance(output, dict):
                                    raise SkillError(
                                        "INVALID_SKILL_OUTPUT",
                                        "Skill output must be an object",
                                        category="contract",
                                    )
                                result = make_skill_result(
                                    name,
                                    "success",
                                    args,
                                    output,
                                    None,
                                    round((perf_counter() - attempt_started) * 1000, 3),
                                )
                            except Exception as exc:
                                result = _error_result(
                                    name,
                                    args,
                                    exc,
                                    round((perf_counter() - attempt_started) * 1000, 3),
                                )
                            retryable = bool(
                                result.get("error") and result["error"].get("retryable") is True
                            )
                            if result["status"] == "success" or not retryable or attempt >= allowed_attempts:
                                break
                            time.sleep(float(backoff_seconds) * (2 ** (attempt - 1)))
                        total_execution_ms = round((perf_counter() - call_started) * 1000, 3)
                        result["latency_ms"] = total_execution_ms
                        if cache_allowed and result["status"] == "success" and cache_key:
                            context.cache.put(
                                cache_key,
                                result,
                                persistable=definition.get("persist_cache", True) is not False,
                                tool_name=name,
                                tool_version=version,
                            )
                except Exception as exc:
                    result = _error_result(
                        name,
                        args,
                        exc,
                        round((perf_counter() - call_started) * 1000, 3),
                    )
        seen_call_ids.add(call["id"])

        observed_latency_ms = round((perf_counter() - call_started) * 1000, 3)
        if result.get("latency_ms") in {None, 0.0}:
            result["latency_ms"] = observed_latency_ms
        content = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        message = make_tool_message(call["id"], call["name"], content, result["status"])
        tool_messages.append(message)
        context.metrics.record(
            name=call["name"],
            status=result["status"],
            latency_ms=observed_latency_ms,
            cache_hit=cache_hit,
            attempts=attempts,
        )
        log_records.append(
            {
                "timestamp": now_iso(),
                "batch_id": effective_batch_id,
                "input_index": index,
                "conversation_id": effective_conversation_id,
                "toolset": selected,
                "schema_mode": mode,
                "tool_call_id": call["id"],
                "name": call["name"],
                "status": result["status"],
                "args": call["args"],
                "skill_result": result,
                "latency_ms": observed_latency_ms,
                "cache_enabled": cache_enabled,
                "cache_hit": cache_hit,
                "cache_key": cache_key,
                "cache_ttl_seconds": context.cache.ttl_seconds if cache_key else None,
                "attempts": attempts,
                "max_attempts": allowed_attempts,
                "retry_count": max(0, attempts - 1),
                "tool_version": (
                    config["tools"].get(call["name"], {}).get("version")
                    if call["name"] in config["tools"]
                    else None
                ),
            }
        )
    batch_report = {
        "batch_id": effective_batch_id,
        "conversation_id": effective_conversation_id,
        "toolset": selected,
        "schema_mode": mode,
        "status": "completed",
        "call_count": len(log_records),
        "calls": [
            {
                key: record.get(key)
                for key in (
                    "input_index",
                    "tool_call_id",
                    "name",
                    "status",
                    "cache_hit",
                    "attempts",
                    "retry_count",
                    "tool_version",
                    "latency_ms",
                )
            }
            for record in log_records
        ],
    }
    context.complete_batch(effective_batch_id, batch_report, tool_messages)
    if outdir:
        write_json(tool_messages, output_dir / "tool_messages.json")
        for record in log_records:
            append_jsonl(record, output_dir / "tool_call_log.jsonl")
        if _feature_enabled(config, "metrics"):
            write_json(context.metrics.snapshot(), output_dir / "tool_metrics.json")
        write_json(batch_report, output_dir / "tool_batch_report.json")
    return tool_messages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate tool schema or execute tool calls.")
    parser.add_argument("--tools_config", required=True)
    parser.add_argument("--toolset", default=None)
    parser.add_argument("--tool_calls")
    parser.add_argument("--schema_mode", choices=("manual", "auto"), default=None)
    parser.add_argument("--conversation_id", default=None)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--retry", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max_attempts", type=int, default=None)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export_schema", action="store_true")
    action.add_argument("--execute", action="store_true")
    parser.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = resolve_cli_path(args.tools_config)
        outdir = resolve_cli_path(args.outdir)
        if args.export_schema:
            if not args.toolset:
                _, config = _load_tools_config(config_path)
                args.toolset = config.get("default_toolset")
            get_tools_schema(
                str(config_path),
                args.toolset,
                str(outdir),
                schema_mode=args.schema_mode,
            )
            print(outdir / "tools_schema.json")
        else:
            if not args.tool_calls:
                raise ValueError("--tool_calls is required with --execute")
            payload = read_json(resolve_cli_path(args.tool_calls))
            tool_calls = payload.get("tool_calls") if isinstance(payload, dict) else payload
            execute_tool_calls(
                tool_calls,
                str(config_path),
                args.toolset,
                str(outdir),
                conversation_id=args.conversation_id,
                schema_mode=args.schema_mode,
                enable_cache=args.cache,
                enable_retry=args.retry,
                max_attempts=args.max_attempts,
            )
            print(outdir / "tool_messages.json")
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
