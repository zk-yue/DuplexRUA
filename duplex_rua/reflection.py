"""JSON schema and parser shared by model adapters."""

import json
import re
from typing import Any

from .types import RuaReflection

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)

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
