"""Per-goal step sizing for asynchronous Cartesian motion, using only arm feedback."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .commands import EEF_WORKSPACE_LIMITS
from .parser import RuaLineParser
from .types import RuaCommand


def parse_delta_turn(
    text: str,
    observed: Sequence[float],
    unproject: Callable[..., tuple[float, float]] | None,
    *,
    gripper_closed: bool = False,
) -> RuaCommand | None:
    """Convert a model-selected image point to one translation, never a trajectory."""
    words = text.strip().split()
    if not words or words[0] != "image_delta":
        parser = RuaLineParser(stop_on_error=True)
        commands = parser.feed(text) + parser.flush()
        return commands[0] if len(commands) == 1 and not parser.invalid else None
    if unproject is None or len(words) != 5 or len(text.strip().splitlines()) != 1:
        return None
    try:
        u, v, height = map(float, words[1:4])
        if not (0 <= u < 640 and 0 <= v < 480 and 0 <= height <= EEF_WORKSPACE_LIMITS["z"][1]):
            return None
        if words[4] == "center":
            # An explicit choice, never a fallback for a missing DZ.
            if gripper_closed or height < EEF_WORKSPACE_LIMITS["z"][0]:
                return None
            dz = height - observed[2]
        else:
            dz = float(words[4])
            if not math.isfinite(dz) or abs(dz) > 0.25:
                return None
        x, y = unproject(u, v, plane_z=height)
        if not math.isfinite(x) or not math.isfinite(y):
            return None
    except (ValueError, OverflowError):
        return None
    return RuaCommand(
        verb="move_delta",
        args={"dx": x - observed[0], "dy": y - observed[1], "dz": dz, "image_target": [u, v, height]},
        raw=text.strip(),
    )


@dataclass(frozen=True)
class DeltaStep:
    target: tuple[float, float, float]
    travel: tuple[float, float, float]
    limited: bool


@dataclass
class GripRecord:
    """A gripper command and tool position, never an assertion about the object."""

    step: int
    closed: bool
    z: float
    peak_z: float = field(init=False)

    def __post_init__(self) -> None:
        self.peak_z = self.z

    def lowered(self, z: float) -> bool:
        return self.closed and self.peak_z - self.z >= 0.04 and self.peak_z - z >= 0.015

    def feedback(self, current_z: float) -> str:
        self.peak_z = max(self.peak_z, current_z)
        rise = current_z - self.z
        if not self.closed:
            return (
                f"Gripper opened at step {self.step}. Check the result. If complete, withdraw clear "
                "and issue done. Leave correctly placed items in place. If unfinished, re-align."
            )
        message = f"Grasp commanded at step {self.step}. Tool rise since then: {rise * 1000:+.0f} mm. "
        if self.lowered(current_z):
            return message + (
                f"Already lifted and lowered {1000 * (self.peak_z - current_z):.0f} mm from peak. "
                "Check the bottom of the carried object against its intended support in both views."
            )
        if rise < 0.04:
            return message + "Check both pads. If carrying, gain clearance or set down if at destination."
        return message + (
            "Did the intended object rise WITH the fingers? If it stayed behind and the jaws are "
            "visibly empty, issue grip open before retrying. If carrying clear, focus on the "
            "destination. Release any held object only when supported. If goal satisfied, issue done."
        )


class DeltaServo:
    """Bound motion from the live pose, damping reversals independently on X and Y."""

    def __init__(self, limit: float):
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Delta step limit must be finite and positive")
        self.limit = limit
        self._previous = [0.0, 0.0]
        self._caps = [limit, limit]
        self._moves: deque[tuple[float, tuple[float, ...], DeltaStep]] = deque(maxlen=2)
        self.blocked = ""
        self._stop_position: tuple[float, ...] = ()
        self._reference: tuple[int, float, float, float] | None = None

    def note_reference(self, step: int, u: float, v: float, height: float) -> None:
        self._reference = (step, u, v, height)

    def reference_feedback(self, step: int, z: float, *, closed: bool) -> str:
        """Keep one estimate across the descent, without executing it a second time."""
        if self._reference is None or step - self._reference[0] > 6:
            return ""
        source, u, v, h = self._reference
        text = (
            f"Step {source} front estimate ({u:g},{v:g}), H={h:.3f} m. "
            "If stationary, keep this centre during descent. Ignore the green tool marker. "
            "Update from vision if moving or misaligned. "
        )
        if closed:
            return text + (
                "For placement, estimate the support top plus the distance from the pad midpoint "
                "to the bottom of the held object. Use this as the release height."
            )
        return text + (
            f"Vertical error H - TCP Z = {h - z:+.3f} m. If aligned above a clear grasp centre, "
            "use center to reach it before closing. Keep tips clear of support."
        )

    def record(self, clock: float, live: Sequence[float], step: DeltaStep) -> None:
        self._moves.append((clock, tuple(live), step))

    def stalled(self, clock: float, position: Sequence[float]) -> str:
        """Detect repeated attempts against a constraint, ignoring in-flight first steps."""
        if len(self._moves) < 2:
            return ""
        (start, origin, first), (_, _, second) = self._moves
        if clock - start < 0.3:
            return ""
        for i, axis in enumerate("XYZ"):
            a, b = first.travel[i], second.travel[i]
            if a * b <= 0 or min(abs(a), abs(b)) < 0.005:
                continue
            direction = math.copysign(1, a)
            if (position[i] - origin[i]) * direction < 0.002:
                return ("+" if direction > 0 else "-") + axis
        return ""

    def check_progress(self, clock: float, live: Sequence[float]) -> str:
        """Latch a stall until a correction produces measurable travel away or sideways."""
        if not self.blocked:
            self.blocked = self.stalled(clock, live)
            if self.blocked:
                self._stop_position = tuple(live)
                self._moves.clear()
        elif self._moves:
            travel = [a - b for a, b in zip(live, self._stop_position, strict=True)]
            i = "XYZ".index(self.blocked[1])
            # Further travel into the obstruction cannot count as recovery.
            if travel[i] * (1 if self.blocked[0] == "+" else -1) > 0:
                travel[i] = 0.0
            if math.hypot(*travel) >= 0.002:
                self.blocked = ""
        return self.blocked

    def _horizontal(self, axis: int, requested: float) -> float:
        previous = self._previous[axis]
        if requested * previous < 0:
            # Avoid bouncing across the target. A persistent correction regains
            # authority progressively. The floor bounds the cap, never the move.
            cap = max(0.010, abs(previous) / 2)
        else:
            cap = self._caps[axis] * 2
        self._caps[axis] = min(self.limit, cap)
        step = math.copysign(min(abs(requested), self._caps[axis]), requested)
        self._previous[axis] = step
        return step

    def resolve(
        self, observed: Sequence[float], live: Sequence[float], requested: Sequence[float]
    ) -> DeltaStep:
        if any(len(v) != 3 or not all(map(math.isfinite, v)) for v in (observed, live, requested)):
            raise ValueError("Expected finite three-axis poses and displacement")
        travel = [0.0] * 3
        limited = False
        for i, delta in enumerate(requested):
            if not delta:
                continue
            # Subtract progress made during inference. If the arm has passed
            # the target, hold. Opposite travel must never enlarge a command.
            remaining = delta - (live[i] - observed[i])
            if remaining * delta <= 0:
                continue
            step = math.copysign(min(abs(delta), abs(remaining), self.limit), delta)
            travel[i] = self._horizontal(i, step) if i < 2 else step
            limited |= abs(travel[i] - remaining) > 1e-6
        dx, dy, dz = travel
        return DeltaStep((live[0] + dx, live[1] + dy, live[2] + dz), (dx, dy, dz), limited)
