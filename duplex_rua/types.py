"""Shared data structures and preset commands for the real-time RUA runtime."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol


def format_ts(ts: float | None = None) -> str:
    """Format Unix timestamp as ``HH:MM:SS.mmm``."""
    t = time.time() if ts is None else ts
    lt = time.localtime(t)
    ms = int(round((t - int(t)) * 1000.0)) % 1000
    return f"{lt.tm_hour:02d}:{lt.tm_min:02d}:{lt.tm_sec:02d}.{ms:03d}"


DEFAULT_PRESET_COMMANDS: tuple[dict[str, str], ...] = (
    {
        "id": "red_on_green",
        "label": "红 → 绿",
        "command": "把红色放到绿色物块上",
        "en": "Put the red cube on top of the green cube",
    },
    {
        "id": "blue_on_green",
        "label": "蓝 → 绿",
        "command": "把蓝色放到绿色物块上",
        "en": "Put the blue cube on top of the green cube",
    },
    {
        "id": "green_on_red",
        "label": "绿 → 红",
        "command": "把绿色放到红色物块上",
        "en": "Put the green cube on top of the red cube",
    },
    {
        "id": "stack_rgb",
        "label": "红-绿-蓝",
        "command": "从下到上依次为红、绿、蓝",
        "en": "Stack from bottom to top: red, green, blue",
    },
    {
        "id": "stack_bgr",
        "label": "蓝-绿-红",
        "command": "从下到上依次为蓝、绿、红",
        "en": "Stack from bottom to top: blue, green, red",
    },
    {
        "id": "unstack_all",
        "label": "全部放回桌面",
        "command": "把所有方块放回桌面",
        "en": "Place all cubes back onto the tabletop",
    },
    {
        "id": "go_home",
        "label": "回到初始位置",
        "command": "回到初始位置",
        "en": "Open the gripper and return to Home",
    },
)


CONVEYOR_PRESET_COMMANDS: tuple[dict[str, str], ...] = (
    {
        "id": "pick_red_belt",
        "label": "抓红块 → 放置区",
        "command": "把传送带上的红色物块抓取并放到放置区",
        "en": "Pick the red cube from the conveyor belt and place it in the drop zone",
    },
    {
        "id": "pick_green_belt",
        "label": "抓绿块 → 放置区",
        "command": "把传送带上的绿色物块抓取并放到放置区",
        "en": "Pick the green cube from the conveyor belt and place it in the drop zone",
    },
    {
        "id": "pick_blue_belt",
        "label": "抓蓝块 → 放置区",
        "command": "把传送带上的蓝色物块抓取并放到放置区",
        "en": "Pick the blue cube from the conveyor belt and place it in the drop zone",
    },
    {
        "id": "go_home",
        "label": "回到初始位置",
        "command": "回到初始位置",
        "en": "Open the gripper and return to Home",
    },
)


@dataclass(frozen=True)
class RuaCommand:
    """One parsed plain-text robot command streamed by the Fast Action brain."""

    verb: str
    args: dict[str, Any]
    raw: str


@dataclass
class RuaActionResult:
    """Outcome of executing a single ``RuaCommand`` on the preemptible 30 Hz sim."""

    command: RuaCommand
    ok: bool = True
    preempted: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0
    steps_taken: int = 0
    detail: dict[str, Any] = field(default_factory=dict)
    finished_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.command.raw,
            "verb": self.command.verb,
            "args": dict(self.command.args),
            "ok": self.ok,
            "preempted": self.preempted,
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "steps_taken": self.steps_taken,
            "detail": dict(self.detail),
        }


MotionState = Literal["stationary", "steady", "changing", "unknown"]


@dataclass(frozen=True)
class TaskContext:
    """Visual hypotheses for a single user goal. Never parsed as robot commands."""

    goal: str
    scene: str
    motion: str
    strategy: str
    risks: str
    success: str
    uncertainty: str
    # The target for the next interaction, not all objects in the scene.
    motion_state: MotionState = "unknown"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class RuaPlan:
    """Visual guidance for the fast loop, with an independent motion-stop signal."""

    advice: str
    emergency_stop: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"advice": self.advice, "emergency_stop": self.emergency_stop, "reason": self.reason}


@dataclass
class RuaReflection:
    """Structured JSON decision returned by the Slow Reflector / Verifier."""

    task_completed: bool
    should_continue: bool
    next_action_plan: str
    reason: str = ""
    elapsed_ms: float = 0.0
    raw_content: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_completed": self.task_completed,
            "should_continue": self.should_continue,
            "next_action_plan": self.next_action_plan,
            "reason": self.reason,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


class RuaSpatialFrame(Protocol):
    """Optional aligned metric observation. Pixel queries always use the front RGB grid."""

    mode: Literal["depth", "cloud"]
    view_jpeg: bytes
    view_description: str

    def sample(self, u: int, v: int) -> dict[str, Any]: ...
    def metadata(self) -> dict[str, Any]: ...
    def depth_png(self) -> bytes: ...
    def cloud_ply(self) -> bytes: ...


@dataclass
class RuaFrameBundle:
    """Synchronized dual-camera JPEG snapshot (640x480 Front D435 + Wrist Cam)."""

    d435_jpeg: bytes
    wrist_jpeg: bytes
    d435_vlm_jpeg: bytes | None = None
    wrist_vlm_jpeg: bytes | None = None
    seq: int = 0
    sim_time_s: float = 0.0
    wall_ts: float = field(default_factory=time.time)
    d435_path: str | None = None
    wrist_path: str | None = None
    proprio: dict[str, Any] | None = None
    spatial: RuaSpatialFrame | None = None
    spatial_path: str | None = None

    @property
    def image_paths(self) -> list[str]:
        """Model-facing images in order. Raw geometry is never uploaded."""
        return [p for p in (self.d435_path, self.wrist_path, self.spatial_path) if p]

    @property
    def ts_str(self) -> str:
        return format_ts(self.wall_ts)


@dataclass
class RuaEvent:
    """Real-time event pushed to SSE subscribers and persisted to events.jsonl."""

    kind: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "ts": round(self.ts, 3),
            "ts_str": format_ts(self.ts),
            **self.data,
        }
