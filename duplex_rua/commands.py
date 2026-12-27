"""Command bounds and reference planes shared by the parser and UR5 adapter."""

import math
import re

CUBE_SIZE = 0.045
CONVEYOR_HEIGHT = 0.036

# Command bounds in metres. IK feasibility also depends on wrist orientation and reach.
EEF_WORKSPACE_LIMITS: dict[str, tuple[float, float]] = {
    "x": (0.30, 0.68),
    "y": (-0.35, 0.35),
    "z": (0.020, 0.34),
}

# Gripper action values in [-1.0, 1.0]: -1.0 = 85 mm open, +0.12 = snug grasp on 45 mm cube.
GRIPPER_PRESETS: dict[str, float] = {
    "open": -1.0,
    "grasp": 0.12,
    "close": 0.60,
}


def clamp_eef_position(position: tuple[float, float, float] | list[float]) -> tuple[float, float, float]:
    """Clamp target TCP (x, y, z) to workcell command bounds."""
    if len(position) != 3:
        raise ValueError(f"Expected 3D position (x, y, z), got {position!r}")
    x, y, z = (float(v) for v in position)
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f"Position values must be finite, got {position!r}")
    cx = min(max(x, EEF_WORKSPACE_LIMITS["x"][0]), EEF_WORKSPACE_LIMITS["x"][1])
    cy = min(max(y, EEF_WORKSPACE_LIMITS["y"][0]), EEF_WORKSPACE_LIMITS["y"][1])
    cz = min(max(z, EEF_WORKSPACE_LIMITS["z"][0]), EEF_WORKSPACE_LIMITS["z"][1])
    return (cx, cy, cz)


def resolve_gripper_command(command: float | int | str) -> float:
    """Resolve a gripper preset name or scalar command into [-1.0, 1.0]."""
    if isinstance(command, str):
        key = command.strip().lower()
        if key in GRIPPER_PRESETS:
            return GRIPPER_PRESETS[key]
        try:
            value = float(key)
        except ValueError as exc:
            raise ValueError(
                f"Unknown gripper command {command!r}; use a float in [-1, 1] or {sorted(GRIPPER_PRESETS)}"
            ) from exc
    else:
        value = float(command)
    if not math.isfinite(value):
        raise ValueError(f"Gripper command must be finite, got {command!r}")
    return min(max(value, -1.0), 1.0)


# Named horizontal reference planes in world metres (tabletop is z=0).
PLANE_Z_PRESETS: dict[str, float] = {
    "table": 0.0,
    "mid": CUBE_SIZE * 0.5,  # 0.0225 m — center of a 45 mm cube resting on tabletop
    "top": CUBE_SIZE,  # 0.0450 m — top face of a 45 mm cube resting on tabletop
    "stack2": CUBE_SIZE * 2.0,  # 0.0900 m — top face of a 2-cube stack
    "belt": CONVEYOR_HEIGHT,  # 0.0360 m — conveyor belt running surface
    "belt_mid": CONVEYOR_HEIGHT + CUBE_SIZE / 2,  # 0.0585 m — center of a 45 mm cube riding on belt
    "belt_top": CONVEYOR_HEIGHT + CUBE_SIZE,  # 0.0810 m — top face of a 45 mm cube riding on belt
}


def resolve_plane_z(plane: str | float | None) -> float:
    """Resolve a named tabletop or conveyor plane or numeric Z in metres."""
    if plane is None:
        return PLANE_Z_PRESETS["top"]
    if isinstance(plane, str):
        key = plane.strip().lower()
        if key in PLANE_Z_PRESETS:
            return PLANE_Z_PRESETS[key]
        plane = key
    z = float(plane)
    if not math.isfinite(z):
        raise ValueError("Projection plane height must be finite")
    return z


_HOME_RE = re.compile(
    r"(?:回(?:到)?(?:初始|默认|原点|home)(?:位置|姿态)?)|\b(?:go\s+home|return\s+(?:to\s+)?home)\b",
    re.IGNORECASE,
)


def is_home_command(text: str) -> bool:
    """Recognize a return-home request without starting the conveyor."""
    return bool(_HOME_RE.search(text))
