from __future__ import annotations

import re
import math
from typing import Any

from skills.errors import SkillError


JSON_TYPES = {"string", "integer", "number", "boolean", "object", "array"}


def build_parameter_schema(tool: dict[str, Any]) -> dict[str, Any]:
    raw_parameters = tool.get("parameters", {})
    if not isinstance(raw_parameters, dict):
        raise ValueError("tool parameters must be an object")
    properties: dict[str, dict[str, Any]] = {}
    for name, definition in raw_parameters.items():
        if not isinstance(name, str) or not name:
            raise ValueError("tool parameter names must be non-empty strings")
        if not isinstance(definition, dict):
            raise ValueError(f"invalid parameter schema for {name}")
        _validate_schema_definition(definition, name)
        properties[name] = dict(definition)
    required = tool.get("required", [])
    if not isinstance(required, list) or not all(isinstance(name, str) and name in properties for name in required):
        raise ValueError("required parameters must reference declared properties")
    if len(set(required)) != len(required):
        raise ValueError("required parameters must be unique")
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _validate_schema_definition(definition: dict[str, Any], path: str) -> None:
    schema_type = definition.get("type")
    if schema_type not in JSON_TYPES:
        raise ValueError(f"invalid parameter type for {path}: {schema_type}")
    if "nullable" in definition and not isinstance(definition["nullable"], bool):
        raise ValueError(f"nullable must be boolean for {path}")
    if "enum" in definition and (
        not isinstance(definition["enum"], list) or not definition["enum"]
    ):
        raise ValueError(f"enum must be a non-empty array for {path}")
    if schema_type == "array" and "items" in definition:
        items = definition["items"]
        if not isinstance(items, dict):
            raise ValueError(f"array items must be an object for {path}")
        _validate_schema_definition(items, f"{path}[]")
    if schema_type == "object" and "properties" in definition:
        properties = definition["properties"]
        if not isinstance(properties, dict):
            raise ValueError(f"object properties must be an object for {path}")
        for child_name, child_definition in properties.items():
            if not isinstance(child_definition, dict):
                raise ValueError(f"invalid object property schema for {path}.{child_name}")
            _validate_schema_definition(child_definition, f"{path}.{child_name}")


def validate_arguments(args: dict[str, Any], parameter_schema: dict[str, Any]) -> None:
    if not isinstance(args, dict):
        raise SkillError(
            "ARGUMENT_TYPE_ERROR",
            "tool arguments must be an object",
            category="validation",
        )
    properties = parameter_schema["properties"]
    missing = [name for name in parameter_schema.get("required", []) if name not in args]
    if missing:
        raise SkillError(
            "MISSING_REQUIRED_ARGUMENT",
            f"missing required parameters: {', '.join(missing)}",
            category="validation",
            details={"missing": missing},
        )
    unknown = sorted(set(args) - set(properties))
    if unknown and parameter_schema.get("additionalProperties") is False:
        raise SkillError(
            "UNKNOWN_ARGUMENT",
            f"unknown parameters: {', '.join(unknown)}",
            category="validation",
            details={"unknown": unknown},
        )
    for name, value in args.items():
        if name in properties:
            _validate_value(value, properties[name], f"$.{name}")


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    if value is None:
        if schema.get("nullable") is True:
            return
        raise SkillError(
            "ARGUMENT_NULL_NOT_ALLOWED",
            f"parameter {path} must not be null",
            category="validation",
            details={"path": path},
        )
    schema_type = schema.get("type")
    valid = False
    if schema_type == "string":
        valid = isinstance(value, str)
    elif schema_type == "integer":
        valid = isinstance(value, int) and not isinstance(value, bool)
    elif schema_type == "number":
        valid = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif schema_type == "boolean":
        valid = isinstance(value, bool)
    elif schema_type == "object":
        valid = isinstance(value, dict)
    elif schema_type == "array":
        valid = isinstance(value, list)
    if not valid:
        raise SkillError(
            "ARGUMENT_TYPE_ERROR",
            f"parameter {path} must be {schema_type}",
            category="validation",
            details={"path": path, "expected": schema_type},
        )
    if "enum" in schema and value not in schema["enum"]:
        raise SkillError(
            "ARGUMENT_ENUM_ERROR",
            f"parameter {path} must be one of {schema['enum']}",
            category="validation",
            details={"path": path, "allowed": schema["enum"]},
        )
    if schema_type == "string":
        if "minLength" in schema and len(value) < schema["minLength"]:
            _raise_range(path, f"length must be at least {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            _raise_limit(path, f"length must not exceed {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            _raise_range(path, "does not match the required pattern")
    elif schema_type in {"integer", "number"}:
        if isinstance(value, float) and not math.isfinite(value):
            _raise_range(path, "must be finite")
        if "minimum" in schema and value < schema["minimum"]:
            _raise_range(path, f"must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            _raise_limit(path, f"must not exceed {schema['maximum']}")
    elif schema_type == "array":
        if "minItems" in schema and len(value) < schema["minItems"]:
            _raise_range(path, f"must contain at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            _raise_limit(path, f"must contain no more than {schema['maxItems']} items")
        if "items" in schema:
            for index, item in enumerate(value):
                _validate_value(item, schema["items"], f"{path}[{index}]")
    elif schema_type == "object" and "properties" in schema:
        nested_schema = {
            "type": "object",
            "properties": schema["properties"],
            "required": schema.get("required", []),
            "additionalProperties": schema.get("additionalProperties", True),
        }
        validate_arguments(value, nested_schema)


def _raise_range(path: str, message: str) -> None:
    raise SkillError(
        "ARGUMENT_RANGE_ERROR",
        f"parameter {path} {message}",
        category="validation",
        details={"path": path},
    )


def _raise_limit(path: str, message: str) -> None:
    raise SkillError(
        "INPUT_LIMIT_EXCEEDED",
        f"parameter {path} {message}",
        category="limit",
        details={"path": path},
    )
