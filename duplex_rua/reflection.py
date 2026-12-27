"""JSON schema and parser shared by model adapters."""

import json
import re
from dataclasses import fields
from typing import Any, get_args

from .types import MotionState, RuaPlan, RuaReflection, TaskContext

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)

TASK_CONTEXT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{field.name: {"type": "string"} for field in fields(TaskContext)},
        "motion_state": {"type": "string", "enum": list(get_args(MotionState))},
    },
    "required": [field.name for field in fields(TaskContext)],
    "additionalProperties": False,
}

PLAN_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "advice": {"type": "string"},
        "emergency_stop": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["advice", "emergency_stop", "reason"],
    "additionalProperties": False,
}

REFLECTION_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task_completed": {"type": "boolean"},
        "should_continue": {"type": "boolean"},
        "next_action_plan": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["task_completed", "should_continue", "next_action_plan", "reason"],
    "additionalProperties": False,
}


def parse_task_context_json(raw: str) -> TaskContext:
    """Reject malformed or excessively long guidance before it reaches either loop."""
    obj = json.loads(raw)
    if isinstance(obj, dict):
        # Older providers returned seven free-text fields. Never infer a velocity
        # class from prose or let a missing label authorize a forecast.
        obj.setdefault("motion_state", "unknown")
    if not isinstance(obj, dict) or obj.keys() != TASK_CONTEXT_OUTPUT_SCHEMA["properties"].keys():
        raise ValueError("Expected exactly the task understanding fields")
    normalized = {}
    for key, value in obj.items():
        if not isinstance(value, str) or not value.strip() or len(value) > 240:
            raise ValueError(f"Expected a short nonempty string for {key}")
        normalized[key] = " ".join(value.split())
    if normalized["motion_state"] not in get_args(MotionState):
        raise ValueError("Invalid target motion state")
    return TaskContext(**normalized)


def parse_plan_json(raw: str) -> RuaPlan:
    """Accept only the planner schema. Never coerce a string such as "false" to a stop."""
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.keys() != PLAN_OUTPUT_SCHEMA["properties"].keys():
        raise ValueError("Expected an object with advice, emergency_stop and reason")
    if not isinstance(obj["emergency_stop"], bool):
        raise ValueError("Planner field emergency_stop must be a JSON boolean")
    if not isinstance(obj["advice"], str) or not isinstance(obj["reason"], str):
        raise ValueError("Planner advice and reason must be strings")
    return RuaPlan(
        advice=obj["advice"].strip(),
        emergency_stop=obj["emergency_stop"],
        reason=obj["reason"].strip(),
    )


def parse_reflection_json(raw: str, *, elapsed_ms: float = 0.0) -> RuaReflection:
    """Parse structured JSON returned by the Slow Reflector into a ``RuaReflection``."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_OBJ_RE.search(text)
        if not match:
            raise ValueError(f"Reflector did not return JSON: {raw[:200]!r}") from None
        obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Reflector JSON must be an object")
    for key in ("task_completed", "should_continue"):
        if not isinstance(obj.get(key), bool):
            raise ValueError(f"Reflector field {key} must be a JSON boolean")
    return RuaReflection(
        task_completed=obj["task_completed"],
        should_continue=obj["should_continue"],
        next_action_plan=str(obj.get("next_action_plan") or "").strip(),
        reason=str(obj.get("reason") or "").strip(),
        elapsed_ms=elapsed_ms,
        raw_content=raw,
    )
