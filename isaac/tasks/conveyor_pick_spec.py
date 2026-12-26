"""Pure-Python specification for the tabletop conveyor-belt dynamic grasping task.

Zero Isaac Sim, USD, or GPU dependencies so geometry, belt kinematics, pose
sampling, and real-time grasping evaluation can be unit-tested offline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from duplex_rua.commands import CONVEYOR_HEIGHT
from isaac.tasks.rgb_stack_spec import (
    CUBE_COLORS,
    CUBE_SIZE,
    DEFAULT_RELEASE_CLEARANCE,
    DEFAULT_TILT_DEG,
    DEFAULT_Z_TOL,
)

# ---------------------------------------------------------------------------
# Tabletop Conveyor Belt Geometry (world metres, tabletop surface at z = 0)
# ---------------------------------------------------------------------------
# Placed across the tabletop long axis (Y) so cubes travel horizontally across
# Front D435 (left = -Y -> right = +Y) well inside the UR5 reach envelope.
CONVEYOR_CENTER_X: float = 0.42
CONVEYOR_CENTER_Y: float = 0.00
CONVEYOR_WIDTH_X: float = 0.16  # X in [0.34, 0.50]
CONVEYOR_LENGTH_Y: float = 0.72  # Y in [-0.36, +0.36]

CONVEYOR_X_MIN: float = CONVEYOR_CENTER_X - CONVEYOR_WIDTH_X / 2.0  # 0.34
CONVEYOR_X_MAX: float = CONVEYOR_CENTER_X + CONVEYOR_WIDTH_X / 2.0  # 0.50
CONVEYOR_Y_MIN: float = CONVEYOR_CENTER_Y - CONVEYOR_LENGTH_Y / 2.0  # -0.36
CONVEYOR_Y_MAX: float = CONVEYOR_CENTER_Y + CONVEYOR_LENGTH_Y / 2.0  # +0.36

# Visual chassis / roller / animated slat parameters (all strictly below the
# PhysX belt contact plane z = CONVEYOR_HEIGHT so cubes never clip into slats,
# and rails stay below belt top so Robotiq fingers never collide during grasps).
CONVEYOR_RAIL_THICKNESS: float = 0.014
CONVEYOR_RAIL_HEIGHT: float = 0.032  # 4 mm below belt running surface
CONVEYOR_VISUAL_BELT_HEIGHT: float = CONVEYOR_HEIGHT - 0.0005  # 35.5 mm (0.5 mm below collider)
CONVEYOR_ROLLER_RADIUS: float = CONVEYOR_VISUAL_BELT_HEIGHT / 2.0  # 17.75 mm (tangent to visual belt)
CONVEYOR_SLAT_COUNT: int = 12
CONVEYOR_SLAT_WIDTH_X: float = CONVEYOR_WIDTH_X - 0.012
CONVEYOR_SLAT_THICKNESS_Y: float = 0.009
CONVEYOR_SLAT_HEIGHT_Z: float = 0.0004  # Top at 35.9 mm: 0.4 mm above visual belt, 0.1 mm below collider

# Default belt speed (m/s) along +Y (left -> right in Front D435).
DEFAULT_BELT_SPEED: float = 0.03
MIN_BELT_SPEED: float = 0.0
MAX_BELT_SPEED: float = 0.20

# Derived grasp & reference heights for a 45 mm cube riding on the belt.
BELT_CUBE_CENTER_Z: float = CONVEYOR_HEIGHT + CUBE_SIZE * 0.5  # 0.0585 m
BELT_CUBE_TOP_Z: float = CONVEYOR_HEIGHT + CUBE_SIZE  # 0.0810 m
BELT_GRASP_Z: float = CONVEYOR_HEIGHT + 0.033  # 0.0690 m (10.5 mm above cube center)
BELT_HOVER_Z: float = CONVEYOR_HEIGHT + 0.145  # 0.1810 m
# Minimum safe TCP Z over the conveyor belt/rails footprint so fingertips never
# press into the z=0.036 m PhysX belt deck and cause a motion_timeout.
CONVEYOR_MIN_TCP_Z: float = CONVEYOR_HEIGHT + 0.028  # 0.0640 m (5 mm below BELT_GRASP_Z)


def clamp_conveyor_tcp_z(
    x: float,
    y: float,
    z: float,
    *,
    belt_height: float = CONVEYOR_HEIGHT,
) -> float:
    """Enforce a safe TCP Z floor above the conveyor deck/rails while preserving drop-zone Z."""
    x_margin = CONVEYOR_RAIL_THICKNESS + 0.015  # front edge 0.529 m < DROP_ZONE_X_MIN (0.540 m)
    y_margin = CONVEYOR_ROLLER_RADIUS + 0.015
    if (CONVEYOR_X_MIN - x_margin) <= float(x) <= (CONVEYOR_X_MAX + x_margin) and (
        CONVEYOR_Y_MIN - y_margin
    ) <= float(y) <= (CONVEYOR_Y_MAX + y_margin):
        min_z = float(belt_height) + 0.028
        return max(float(z), min_z)
    return float(z)


# ---------------------------------------------------------------------------
# Front Tabletop Drop Zone (in front of conveyor belt, oak tabletop z = 0)
# ---------------------------------------------------------------------------
DROP_ZONE_CENTER: tuple[float, float] = (0.60, 0.00)
DROP_ZONE_SIZE: tuple[float, float] = (0.12, 0.18)  # X in [0.54, 0.66], Y in [-0.09, +0.09]
DROP_ZONE_X_MIN: float = DROP_ZONE_CENTER[0] - DROP_ZONE_SIZE[0] / 2.0
DROP_ZONE_X_MAX: float = DROP_ZONE_CENTER[0] + DROP_ZONE_SIZE[0] / 2.0
DROP_ZONE_Y_MIN: float = DROP_ZONE_CENTER[1] - DROP_ZONE_SIZE[1] / 2.0
DROP_ZONE_Y_MAX: float = DROP_ZONE_CENTER[1] + DROP_ZONE_SIZE[1] / 2.0
DROP_ZONE_PLACE_Z: float = 0.036

# Deterministic initial cube Y offsets along the upstream/mid belt when moving +Y.
# 13 cm center-to-center spacing gives ample room for the 85 mm gripper fingers
# while giving ~13 s / 18 s / 22 s tracking windows at 0.03 m/s.
DEFAULT_CONVEYOR_CUBE_Y: dict[str, float] = {
    "red": -0.30,
    "green": -0.17,
    "blue": -0.04,
}


def validate_belt_speed(speed: float) -> float:
    """Validate belt linear speed (m/s). Negative values reverse direction (-Y)."""
    val = float(speed)
    if not math.isfinite(val):
        raise ValueError(f"Belt speed must be finite, got {speed!r}")
    if abs(val) > MAX_BELT_SPEED:
        raise ValueError(f"Belt speed magnitude must be <= {MAX_BELT_SPEED} m/s, got {val}")
    return val


def compute_belt_slat_y_positions(
    travel_offset_m: float,
    *,
    count: int = CONVEYOR_SLAT_COUNT,
    y_min: float = CONVEYOR_Y_MIN,
    y_max: float = CONVEYOR_Y_MAX,
) -> list[float]:
    """Return world Y centers for animated visual slats wrapped along ``[y_min, y_max)``."""
    length = float(y_max - y_min)
    if count <= 0 or length <= 0.0:
        return []
    spacing = length / float(count)
    return [y_min + ((i * spacing + float(travel_offset_m)) % length) for i in range(count)]


def sample_conveyor_cube_poses(
    rng: np.random.Generator | None = None,
    *,
    randomize: bool = True,
    belt_speed: float = DEFAULT_BELT_SPEED,
    cube_size: float = CUBE_SIZE,
    belt_height: float = CONVEYOR_HEIGHT,
    clearance: float = 0.0005,
    x_jitter: float = 0.014,
    y_jitter: float = 0.015,
    yaw_range_deg: float = 18.0,
) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    """Sample non-overlapping initial cube poses on the upstream portion of the belt."""
    z = float(belt_height) + float(clearance) + float(cube_size) / 2.0
    sign = -1.0 if float(belt_speed) < 0.0 else 1.0
    base_ys = [sign * DEFAULT_CONVEYOR_CUBE_Y[c] for c in CUBE_COLORS]

    if not randomize:
        return {
            color: ((CONVEYOR_CENTER_X, float(y), z), (1.0, 0.0, 0.0, 0.0))
            for color, y in zip(CUBE_COLORS, base_ys, strict=True)
        }

    if rng is None:
        rng = np.random.default_rng()

    order = list(CUBE_COLORS)
    rng.shuffle(order)
    poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {}
    for color, y0 in zip(order, base_ys, strict=True):
        x = CONVEYOR_CENTER_X + float(rng.uniform(-x_jitter, x_jitter))
        y = float(y0) + float(rng.uniform(-y_jitter, y_jitter))
        # Keep comfortably inside belt ends.
        y = min(max(y, CONVEYOR_Y_MIN + 0.045), CONVEYOR_Y_MAX - 0.045)
        yaw = math.radians(float(rng.uniform(-yaw_range_deg, yaw_range_deg)))
        quat_wxyz = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
        poses[color] = ((x, y, z), quat_wxyz)
    return poses


def _cube_tilt_deg(quat_wxyz: np.ndarray) -> float:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    rot = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    cos_align = float(np.clip(np.max(np.abs(rot[2, :])), 0.0, 1.0))
    return float(math.degrees(math.acos(cos_align)))


def is_on_belt(
    pos_xyz: np.ndarray | tuple[float, float, float],
    *,
    cube_size: float = CUBE_SIZE,
    belt_height: float = CONVEYOR_HEIGHT,
) -> bool:
    """Return True if a cube is currently resting on the conveyor belt surface."""
    p = np.asarray(pos_xyz, dtype=np.float64)
    expected_z = belt_height + cube_size * 0.5
    return bool(
        CONVEYOR_X_MIN - 0.015 <= p[0] <= CONVEYOR_X_MAX + 0.015
        and CONVEYOR_Y_MIN - 0.015 <= p[1] <= CONVEYOR_Y_MAX + 0.015
        and abs(float(p[2]) - expected_z) <= 0.018
    )


def is_in_drop_zone(
    pos_xyz: np.ndarray | tuple[float, float, float],
    quat_wxyz: np.ndarray | tuple[float, float, float, float] | None = None,
    *,
    cube_size: float = CUBE_SIZE,
    ground_height: float = 0.0,
    z_tol: float = DEFAULT_Z_TOL,
    tilt_tol_deg: float = DEFAULT_TILT_DEG + 3.0,
    margin: float = 0.010,
) -> bool:
    """Return True if a cube rests stably inside the front tabletop drop zone."""
    p = np.asarray(pos_xyz, dtype=np.float64)
    in_xy = (
        DROP_ZONE_X_MIN - margin <= p[0] <= DROP_ZONE_X_MAX + margin
        and DROP_ZONE_Y_MIN - margin <= p[1] <= DROP_ZONE_Y_MAX + margin
    )
    on_table = abs(float(p[2]) - (ground_height + cube_size * 0.5)) <= max(z_tol, 0.012)
    flat = (
        True
        if quat_wxyz is None
        else (_cube_tilt_deg(np.asarray(quat_wxyz, dtype=np.float64)) <= tilt_tol_deg)
    )
    return bool(in_xy and on_table and flat)


def is_cube_missed(
    pos_xyz: np.ndarray | tuple[float, float, float],
    *,
    belt_speed: float = DEFAULT_BELT_SPEED,
    held: bool = False,
    in_drop_zone: bool = False,
    cube_size: float = CUBE_SIZE,
    belt_height: float = CONVEYOR_HEIGHT,
) -> bool:
    """Return True if a cube passed off the conveyor exit or fell off the belt without being placed."""
    if held or in_drop_zone:
        return False
    p = np.asarray(pos_xyz, dtype=np.float64)
    if p[2] < -0.05:
        return True  # Fell off the table completely.
    # Exited the downstream end of the conveyor belt.
    if belt_speed >= 0.0 and p[1] > CONVEYOR_Y_MAX + 0.015:
        return True
    if belt_speed < 0.0 and p[1] < CONVEYOR_Y_MIN - 0.015:
        return True
    # Knocked off the belt onto the tabletop outside the drop zone.
    if p[2] < belt_height + cube_size * 0.25 and not is_on_belt(
        p, cube_size=cube_size, belt_height=belt_height
    ):
        return True
    return False


@dataclass(frozen=True)
class ConveyorPickEvalResult:
    """Structured offline benchmark evaluation for conveyor-belt grasping."""

    target_color: str
    on_belt: bool
    held: bool
    lifted_off_belt: bool
    in_drop_zone: bool
    released: bool
    missed: bool
    completed: bool
    dist_to_drop_zone_m: float
    target_pos: tuple[float, float, float]


def evaluate_conveyor_pick(
    poses: dict[
        str,
        tuple[np.ndarray | tuple[float, float, float], np.ndarray | tuple[float, float, float, float]],
    ],
    target_color: str,
    *,
    tcp_pos: np.ndarray | tuple[float, float, float],
    gripper_gap_m: float,
    belt_speed: float = DEFAULT_BELT_SPEED,
    cube_size: float = CUBE_SIZE,
    belt_height: float = CONVEYOR_HEIGHT,
    ground_height: float = 0.0,
    release_clearance_m: float = DEFAULT_RELEASE_CLEARANCE,
) -> ConveyorPickEvalResult:
    """Evaluate dynamic conveyor-belt pick-and-place into the tabletop drop zone."""
    color = target_color.strip().lower()
    if color not in CUBE_COLORS:
        raise ValueError(f"Expected target color in {CUBE_COLORS}, got {target_color!r}")

    pos_raw, quat_raw = poses[color]
    p = np.asarray(pos_raw, dtype=np.float64)
    q = np.asarray(quat_raw, dtype=np.float64)
    tcp = np.asarray(tcp_pos, dtype=np.float64)

    dist_tcp = float(np.linalg.norm(p - tcp))
    held = bool(
        gripper_gap_m <= cube_size + 0.015
        and dist_tcp < 0.045
        and p[2] > ground_height + cube_size * 0.5 + 0.012
    )
    on_belt = bool(is_on_belt(p, cube_size=cube_size, belt_height=belt_height) and not held)
    lifted_off_belt = bool(held and p[2] >= belt_height + cube_size * 0.5 + 0.045)
    in_dz = bool(is_in_drop_zone(p, q, cube_size=cube_size, ground_height=ground_height))
    is_open = bool(gripper_gap_m >= cube_size + 0.015)
    released = bool(is_open and dist_tcp >= release_clearance_m)
    missed = bool(
        is_cube_missed(
            p,
            belt_speed=belt_speed,
            held=held,
            in_drop_zone=in_dz,
            cube_size=cube_size,
            belt_height=belt_height,
        )
    )
    completed = bool(in_dz and released and not held)
    dz_center = np.array([DROP_ZONE_CENTER[0], DROP_ZONE_CENTER[1], ground_height + cube_size * 0.5])
    dist_dz = float(np.linalg.norm(p[:2] - dz_center[:2]))

    return ConveyorPickEvalResult(
        target_color=color,
        on_belt=on_belt,
        held=held,
        lifted_off_belt=lifted_off_belt,
        in_drop_zone=in_dz,
        released=released,
        missed=missed,
        completed=completed,
        dist_to_drop_zone_m=round(dist_dz, 4),
        target_pos=(round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)),
    )
