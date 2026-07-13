from __future__ import annotations

import importlib
import inspect
import json
import re
import types
from collections.abc import Callable
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from b3.validation import build_parameter_schema


_SECTION_PATTERN = re.compile(r"^(Args|Arguments|Parameters|Returns|Raises):\s*$")
_ARG_PATTERN = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$")


def _parse_google_docstring(documentation: str | None) -> dict[str, Any]:
    if not documentation:
        return {"summary": "", "args": {}, "returns": ""}
    lines = inspect.cleandoc(documentation).splitlines()
    summary_lines: list[str] = []
    argument_docs: dict[str, str] = {}
    returns_lines: list[str] = []
    section: str | None = None
    current_argument: str | None = None
    for raw_line in lines:
        stripped = raw_line.strip()
        section_match = _SECTION_PATTERN.match(stripped)
        if section_match:
            section = section_match.group(1)
            current_argument = None
            continue
        if section is None:
            if stripped:
                summary_lines.append(stripped)
            continue
        if section in {"Args", "Arguments", "Parameters"}:
            match = _ARG_PATTERN.match(raw_line)
            if match:
                current_argument = match.group(1)
                argument_docs[current_argument] = match.group(2).strip()
            elif current_argument and stripped:
                argument_docs[current_argument] = (
                    f"{argument_docs[current_argument]} {stripped}".strip()
                )
        elif section == "Returns" and stripped:
            returns_lines.append(stripped)
    return {
        "summary": " ".join(summary_lines).strip(),
        "args": argument_docs,
        "returns": " ".join(returns_lines).strip(),
    }


def _primitive_schema(annotation: Any) -> dict[str, Any] | None:
    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is type(None):
        return {"type": "null"}
    return None


def annotation_to_schema(annotation: Any) -> dict[str, Any]:
    if annotation is Any:
        return {}
    primitive = _primitive_schema(annotation)
    if primitive is not None:
        return primitive
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Literal:
        if not arguments:
            raise ValueError("Literal annotation must contain values")
        value_types = {type(value) for value in arguments}
        if len(value_types) != 1 or type(None) in value_types:
            raise ValueError("Literal values must share one non-null primitive type")
        schema = _primitive_schema(next(iter(value_types)))
        if schema is None:
            raise ValueError("Literal supports only string, integer, number, or boolean values")
        return {**schema, "enum": list(arguments)}
    if origin in {list, tuple} or annotation in {list, tuple}:
        item_annotation = arguments[0] if arguments else Any
        return {"type": "array", "items": annotation_to_schema(item_annotation)}
    if origin is dict or annotation is dict:
        value_annotation = arguments[1] if len(arguments) == 2 else Any
        return {
            "type": "object",
            "additionalProperties": annotation_to_schema(value_annotation),
        }
    if origin in {Union, types.UnionType}:
        nullable = type(None) in arguments
        non_null = [argument for argument in arguments if argument is not type(None)]
        if len(non_null) == 1:
            schema = annotation_to_schema(non_null[0])
            if nullable:
                schema["nullable"] = True
            return schema
        schemas = [annotation_to_schema(argument) for argument in non_null]
        result: dict[str, Any] = {"anyOf": schemas}
        if nullable:
            result["nullable"] = True
        return result
    raise ValueError(f"unsupported annotation: {annotation!r}")


def load_registered_function(
    tool_name: str,
    definition: dict[str, Any],
) -> Callable[..., Any]:
    module_name = definition.get("module")
    function_name = definition.get("function")
    if not isinstance(module_name, str) or not module_name:
        raise ValueError(f"tool {tool_name} has an invalid module")
    if not isinstance(function_name, str) or not function_name:
        raise ValueError(f"tool {tool_name} has an invalid function")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f"tool {tool_name} module cannot be imported: {module_name}") from exc
    function = getattr(module, function_name, None)
    if not callable(function):
        raise ValueError(f"tool {tool_name} function is not callable: {function_name}")
    if function_name != tool_name or getattr(function, "__name__", None) != function_name:
        raise ValueError(
            f"tool registration name mismatch: key={tool_name}, function={function_name}"
        )
    return function


def build_manual_tool_schema(tool_name: str, definition: dict[str, Any]) -> dict[str, Any]:
    description = definition.get("description")
    returns = definition.get("returns")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"tool {tool_name} missing description")
    if not isinstance(returns, dict):
        raise ValueError(f"tool {tool_name} returns must be an object")
    return {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": description,
            "parameters": build_parameter_schema(definition),
            "x-returns": {"type": "object", "properties": returns},
        },
    }


def build_auto_tool_schema(
    tool_name: str,
    definition: dict[str, Any],
    injected_parameters: set[str],
) -> tuple[dict[str, Any], Callable[..., Any]]:
    function = load_registered_function(tool_name, definition)
    signature = inspect.signature(function)
    try:
        hints = get_type_hints(function)
    except Exception as exc:
        raise ValueError(f"tool {tool_name} type hints cannot be resolved: {exc}") from exc
    docs = _parse_google_docstring(inspect.getdoc(function))
    if not docs["summary"]:
        raise ValueError(f"tool {tool_name} docstring must start with a summary")
    if not docs["returns"]:
        raise ValueError(f"tool {tool_name} docstring must contain Returns")
    if "return" not in hints or hints["return"] in {None, type(None)}:
        raise ValueError(f"tool {tool_name} must have a non-empty return annotation")

    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []
    for name, parameter in signature.parameters.items():
        if name in injected_parameters:
            continue
        if parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
            raise ValueError(f"tool {tool_name} cannot expose variadic parameter {name}")
        if name not in hints:
            raise ValueError(f"tool {tool_name} parameter {name} is missing an annotation")
        description = docs["args"].get(name)
        if not description:
            raise ValueError(f"tool {tool_name} parameter {name} is missing Args documentation")
        parameter_schema = annotation_to_schema(hints[name])
        parameter_schema["description"] = description
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
        else:
            try:
                json.dumps(parameter.default)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"tool {tool_name} parameter {name} has a non-JSON default"
                ) from exc
            parameter_schema["default"] = parameter.default
        properties[name] = parameter_schema
    return_schema = annotation_to_schema(hints["return"])
    return_schema["description"] = docs["returns"]
    schema = {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": docs["summary"],
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            "x-returns": return_schema,
        },
    }
    return schema, function


def compare_tool_schemas(
    tool_name: str,
    manual: dict[str, Any],
    automatic: dict[str, Any],
) -> dict[str, Any]:
    manual_function = manual["function"]
    auto_function = automatic["function"]
    manual_parameters = manual_function["parameters"]
    auto_parameters = auto_function["parameters"]
    manual_properties = manual_parameters["properties"]
    auto_properties = auto_parameters["properties"]
    manual_names = set(manual_properties)
    auto_names = set(auto_properties)
    common_names = sorted(manual_names & auto_names)

    type_mismatches = []
    enum_mismatches = []
    nullable_mismatches = []
    default_mismatches = []
    description_mismatches = []
    for name in common_names:
        manual_definition = manual_properties[name]
        auto_definition = auto_properties[name]
        if manual_definition.get("type") != auto_definition.get("type"):
            type_mismatches.append(
                {
                    "parameter": name,
                    "manual": manual_definition.get("type"),
                    "auto": auto_definition.get("type"),
                }
            )
        if manual_definition.get("enum") != auto_definition.get("enum"):
            enum_mismatches.append(
                {
                    "parameter": name,
                    "manual": manual_definition.get("enum"),
                    "auto": auto_definition.get("enum"),
                }
            )
        if bool(manual_definition.get("nullable")) != bool(auto_definition.get("nullable")):
            nullable_mismatches.append(
                {
                    "parameter": name,
                    "manual": bool(manual_definition.get("nullable")),
                    "auto": bool(auto_definition.get("nullable")),
                }
            )
        if manual_definition.get("default", inspect.Parameter.empty) != auto_definition.get(
            "default", inspect.Parameter.empty
        ):
            default_mismatches.append(
                {
                    "parameter": name,
                    "manual": manual_definition.get("default", "<missing>"),
                    "auto": auto_definition.get("default", "<missing>"),
                }
            )
        if manual_definition.get("description", "").strip() != auto_definition.get(
            "description", ""
        ).strip():
            description_mismatches.append(name)

    required_manual = set(manual_parameters.get("required", []))
    required_auto = set(auto_parameters.get("required", []))
    structural_count = (
        len(manual_names - auto_names)
        + len(auto_names - manual_names)
        + len(required_manual - required_auto)
        + len(required_auto - required_manual)
        + len(type_mismatches)
        + len(enum_mismatches)
        + len(nullable_mismatches)
        + len(default_mismatches)
    )
    return {
        "tool": tool_name,
        "compatible": structural_count == 0,
        "structural_difference_count": structural_count,
        "manual_only_parameters": sorted(manual_names - auto_names),
        "auto_only_parameters": sorted(auto_names - manual_names),
        "required_only_manual": sorted(required_manual - required_auto),
        "required_only_auto": sorted(required_auto - required_manual),
        "type_mismatches": type_mismatches,
        "enum_mismatches": enum_mismatches,
        "nullable_mismatches": nullable_mismatches,
        "default_mismatches": default_mismatches,
        "description_mismatches": description_mismatches,
    }


def build_schema_diff_report(
    tool_names: list[str],
    definitions: dict[str, dict[str, Any]],
    injected_parameters: set[str],
) -> dict[str, Any]:
    reports = []
    errors = []
    for name in tool_names:
        definition = definitions[name]
        try:
            manual = build_manual_tool_schema(name, definition)
            automatic, _ = build_auto_tool_schema(name, definition, injected_parameters)
            reports.append(compare_tool_schemas(name, manual, automatic))
        except Exception as exc:
            errors.append({"tool": name, "type": type(exc).__name__, "message": str(exc)})
    structural_differences = sum(report["structural_difference_count"] for report in reports)
    return {
        "status": "success" if not errors else "error",
        "tool_count": len(tool_names),
        "compared_tool_count": len(reports),
        "compatible_tool_count": sum(report["compatible"] for report in reports),
        "structural_difference_count": structural_differences,
        "registration_errors": errors,
        "tools": reports,
    }
