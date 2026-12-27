"""Per-goal visual planning memory, shared on the runtime's event loop."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .interfaces import RuaPlanner
from .types import RuaPlan


@dataclass(frozen=True)
class ToolState:
    """Only the measured state needed to check whether visual advice still applies."""

    xyz: tuple[float, ...]
    rpy: tuple[float, ...]
    grip: float

    @classmethod
    def from_pose(cls, state: dict[str, Any]) -> ToolState:
        pose = state.get("eef_pose", {})
        return cls(
            tuple(pose.get("position", ())),
            tuple(pose.get("rpy_deg", (0, 0, pose.get("yaw_deg", 0)))),
            state.get("gripper", {}).get("command", -1.0),
        )

    def matches(self, other: ToolState) -> bool:
        return (
            len(self.xyz) == len(other.xyz) == 3
            and math.dist(self.xyz, other.xyz) <= 0.035
            and self.grip == other.grip
            and len(self.rpy) == len(other.rpy) == 3
            and all(abs(math.remainder(a - b, 360)) <= 12 for a, b in zip(self.rpy, other.rpy, strict=True))
        )


@dataclass(frozen=True)
class PlanUpdate:
    """Publish the assessment and the identity of its source frame together."""

    plan: RuaPlan
    captured_at: float
    request_id: int
    source: ToolState | None = None

    @property
    def age_s(self) -> float:
        return time.monotonic() - self.captured_at


@dataclass
class PlanningMemory:
    """Only the latest finished assessment is eligible for a new action turn."""

    epoch: int
    max_age_s: float
    recent: deque[str] = field(default_factory=lambda: deque(maxlen=6))
    in_flight: bool = False
    updates: int = 0
    errors: int = 0
    latest: PlanUpdate | None = None
    _last_delta_read: int = 0

    def delta_advice(self, current: ToolState) -> str:
        """Never replay a correction after the arm has left its source pose."""
        update = self.latest
        if update is None or update.request_id <= self._last_delta_read:
            return ""
        self._last_delta_read = update.request_id
        if update.age_s >= 2.0 or update.source is None or not update.source.matches(current):
            return ""
        return self.advice

    def record_action(self, kind: str, data: dict[str, Any]) -> None:
        # Never forward benchmark, trigger or simulator detail fields.
        if data.get("epoch") != self.epoch:
            return
        if kind == "action.emit" and data["verb"] not in ("say", "done", "noop", "escalate"):
            self.recent.append(data["raw"][:120])
        elif kind == "action.result" and not data["ok"]:
            self.recent.append(f"{data['verb']} failed: {str(data.get('error') or 'not reached')[:80]}")

    def prompt(self, goal: str, observation: str) -> str:
        return (
            f"ACTIVE USER GOAL: {goal}\n"
            f"Recent commands (may still be executing): {' -> '.join(self.recent) or '(none)'}\n"
            f"{observation}\n"
            "Assess progress and risk. Return only the requested planning JSON."
        )

    @property
    def advice(self) -> str:
        update = self.latest
        if update is None or update.plan.emergency_stop or update.age_s >= self.max_age_s:
            return ""
        return " ".join(update.plan.advice.split())[:400]

    @property
    def stop_reason(self) -> str:
        update = self.latest
        if update and update.plan.emergency_stop:
            return update.plan.reason or "Planner requested an emergency stop"
        return ""

    def status(self, planner: RuaPlanner | None) -> dict[str, Any]:
        return {
            "enabled": planner is not None,
            "model": planner.model if planner else None,
            "in_flight": self.in_flight,
            "updates": self.updates,
            "errors": self.errors,
            "advice": self.advice,
            "age_s": round(self.latest.age_s, 2) if self.latest else None,
            "stop_reason": self.stop_reason,
        }
