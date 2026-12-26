"""Pure-Python specification for the language-conditioned RGB cube stacking task.

This module has no Isaac Sim, USD, or GPU dependencies so that geometry, language
parsing, pose sampling, and evaluation can be unit-tested offline.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from duplex_rua.commands import CUBE_SIZE
from isaac.workcell import geometry as workcell_geom

CUBE_COLORS: tuple[str, str, str] = ("red", "green", "blue")
CUBE_RGB: dict[str, tuple[float, float, float]] = {
    "red": (0.82, 0.14, 0.14),
    "green": (0.14, 0.68, 0.24),
    "blue": (0.14, 0.34, 0.84),
}
CUBE_ZH_SHORT: dict[str, str] = {"red": "红", "green": "绿", "blue": "蓝"}
CUBE_ZH_LONG: dict[str, str] = {"red": "红色", "green": "绿色", "blue": "蓝色"}

# 45 mm cubes fit comfortably inside the 85 mm Robotiq 2F-85
# opening even when rotated 45 deg (diagonal ~63.6 mm), and a 3-cube stack
# reaches ~135 mm, staying well inside the D435 camera frustum.
CUBE_DENSITY = 0.075 / CUBE_SIZE**3  # kg/m³, 75 g for the default 45 mm cube
TASK_CAMERA_SIZE: tuple[int, int] = (640, 480)
WRIST_CAM_TILT = math.radians(22.0)
WRIST_CAM_POS = (0.0, 0.065, 0.030)
WRIST_CAM_ROS_WXYZ = (math.cos(WRIST_CAM_TILT / 2), math.sin(WRIST_CAM_TILT / 2), 0.0, 0.0)
WRIST_CAM_FOCAL_MM = workcell_geom.CAMERA_APERTURE_MM / (2 * math.tan(math.radians(75.0) / 2))
WRIST_CAM_CLIP = (0.01, 3.0)
# Open-gripper IK solution for TASK_HOME_TCP with the wrist optical mount upright
# (wrist quaternion wxyz = [0, sqrt(0.5), sqrt(0.5), 0]). Order follows ARM_JOINT_NAMES.
TASK_HOME_DEG = (-139.68176, -139.10410, -116.60224, -47.19787, -122.62526, 129.80290)
# Center-tabletop starting TCP for stacking & RUA tasks (directly above table center x=0.45, y=0.0).
TASK_HOME_TCP: tuple[float, float, float] = (
    float(workcell_geom.TABLE_CENTER[0]),
    float(workcell_geom.TABLE_CENTER[1]),
    float(workcell_geom.HOME_TCP[2]),
)


ALL_ORDERS: tuple[tuple[str, str, str], ...] = tuple(itertools.permutations(CUBE_COLORS))
DEFAULT_ORDER: tuple[str, str, str] = ("red", "green", "blue")

# Tabletop workspace bounds verified inside both D435 RGB framing and the UR5
# low-Z (tabletop grasp) reach envelope from LEFT_MOUNT_POS = (0, 0.214, 0.586).
SPAWN_X_RANGE: tuple[float, float] = (0.38, 0.54)
SPAWN_Y_RANGE: tuple[float, float] = (-0.15, 0.16)
SPAWN_YAW_RANGE: tuple[float, float] = (-math.radians(25.0), math.radians(25.0))
MIN_CUBE_SEPARATION: float = 0.105

# Clean deterministic initial layout (x, y) in metres.
DEFAULT_CUBE_XY: dict[str, tuple[float, float]] = {
    "red": (0.46, -0.12),
    "green": (0.46, 0.01),
    "blue": (0.46, 0.14),
}

# Default evaluation tolerances.
DEFAULT_XY_TOL: float = 0.018
DEFAULT_Z_TOL: float = 0.009
DEFAULT_TILT_DEG: float = 12.0
DEFAULT_RELEASE_CLEARANCE: float = 0.055

_ZH_TEMPLATES: tuple[str, ...] = (
    "请将三个RGB小方块堆叠起来，从下到上依次为{b_short}、{m_short}、{t_short}。",
    "从下到上依次把{b_long}、{m_long}、{t_long}三个方块堆叠成一摞。",
    "把{m_long}方块放到{b_long}方块上面，再把{t_long}方块放到{m_long}方块上面。",
    "请把三个方块叠成一摞，从上到下依次为{t_short}、{m_short}、{b_short}。",
)
_EN_TEMPLATES: tuple[str, ...] = (
    "Stack the three RGB cubes from bottom to top: {b}, {m}, {t}.",
    "Place the {m} cube on top of the {b} cube, then place the {t} cube on top of the {m} cube.",
    "Stack the three cubes so that from top to bottom they are {t}, {m}, {b}.",
)

_COLOR_WORD_RE = re.compile(
    r"(?:红色|红块|红方块|红|绿色|绿块|绿方块|绿|蓝色|蓝块|蓝方块|蓝|\bred\b|\bgreen\b|\bblue\b)",
    re.IGNORECASE,
)
_TOP_TO_BOTTOM_RE = re.compile(
    r"(?:从上到下|自上而下|由上到下|由上至下|从上往下|从顶到底|top[\s-]+to[\s-]+bottom|top[\s-]+down)",
    re.IGNORECASE,
)
_BOTTOM_TO_TOP_RE = re.compile(
    r"(?:从下到上|自下而上|由下到上|由下至上|从下往上|从底到顶|bottom[\s-]+to[\s-]+top|bottom[\s-]+up)",
    re.IGNORECASE,
)

_TOKEN_TO_COLOR: dict[str, str] = {
    "红": "red",
    "红色": "red",
    "红块": "red",
    "红方块": "red",
    "red": "red",
    "r": "red",
    "绿": "green",
    "绿色": "green",
    "绿块": "green",
    "绿方块": "green",
    "green": "green",
    "g": "green",
    "蓝": "blue",
    "蓝色": "blue",
    "蓝块": "blue",
    "蓝方块": "blue",
    "blue": "blue",
    "b": "blue",
}

_COLOR_ATOM = r"(?:红色|红块|红方块|红|绿色|绿块|绿方块|绿|蓝色|蓝块|蓝方块|蓝|red|green|blue)"
_OBJ_SUFFIX_ZH = r"(?:色)?(?:小)?(?:正方(?:形|体))?(?:物块|方块|木块|块)?"
_OBJ_SUFFIX_EN = r"(?:\s+(?:cube|block))?"

_REL_PATTERNS: tuple[tuple[re.Pattern[str], bool], ...] = (
    # (pattern, first_is_upper)
    (
        re.compile(
            rf"(?:把|将)?\s*({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:放|摆|叠|堆|置|落)[在到]?\s*"
            rf"({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:的)?(?:正)?(?:上面|上边|上方|顶上|顶部|上)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            rf"({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:在|位于|叠在|放在)\s*"
            rf"({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:的)?(?:正)?(?:上面|上边|上方|顶上|上)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            rf"(?:把|将)?\s*({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:放|摆|压|垫)[在到]?\s*"
            rf"({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:的)?(?:正)?(?:下面|下边|下方|底下|底部|下)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        re.compile(
            rf"({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:在|位于)\s*"
            rf"({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:的)?(?:正)?(?:下面|下边|下方|底下|下)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        re.compile(
            rf"\b(?:put|place|stack)\s+(?:the\s+)?(red|green|blue){_OBJ_SUFFIX_EN}\s+"
            rf"(?:on\s+top\s+of|onto|on|above|over)\s+(?:the\s+)?(red|green|blue){_OBJ_SUFFIX_EN}\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            rf"\b(red|green|blue){_OBJ_SUFFIX_EN}\s+(?:is\s+)?(?:on\s+top\s+of|on|above|over)\s+"
            rf"(?:the\s+)?(red|green|blue){_OBJ_SUFFIX_EN}\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            rf"\b(red|green|blue){_OBJ_SUFFIX_EN}\s+(?:is\s+)?(?:under|below|beneath|underneath)\s+"
            rf"(?:the\s+)?(red|green|blue){_OBJ_SUFFIX_EN}\b",
            re.IGNORECASE,
        ),
        False,
    ),
)

_SLOT_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (
        re.compile(
            rf"({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:在|放在|位于|垫在|为)?\s*"
            r"(?:最下面|最底下|最底层|最底部|底层|底部|最下|最底)",
            re.IGNORECASE,
        ),
        0,
    ),
    (
        re.compile(
            rf"(?:最下面|最底下|最底层|最底部|底层|底部)\s*(?:是|为|:|：)?\s*({_COLOR_ATOM})",
            re.IGNORECASE,
        ),
        0,
    ),
    (
        re.compile(
            rf"({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:在|放在|位于|为)?\s*(?:中间|中层|居中|第二层)",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        re.compile(
            rf"(?:中间|中层|第二层)\s*(?:是|为|:|：)?\s*({_COLOR_ATOM})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        re.compile(
            rf"({_COLOR_ATOM}){_OBJ_SUFFIX_ZH}\s*(?:在|放在|位于|为)?\s*"
            r"(?:最上面|最顶层|最顶部|顶层|顶部|最上|最顶)",
            re.IGNORECASE,
        ),
        2,
    ),
    (
        re.compile(
            rf"(?:最上面|最顶层|最顶部|顶层|顶部)\s*(?:是|为|:|：)?\s*({_COLOR_ATOM})",
            re.IGNORECASE,
        ),
        2,
    ),
    (
        re.compile(
            rf"\b(red|green|blue){_OBJ_SUFFIX_EN}\s+(?:is\s+)?(?:at\s+the\s+|on\s+the\s+)?(?:bottom|base)\b",
            re.IGNORECASE,
        ),
        0,
    ),
    (
        re.compile(r"\b(?:bottom|base)\s*(?:is|:)\s*(?:the\s+)?(red|green|blue)\b", re.IGNORECASE),
        0,
    ),
    (
        re.compile(
            rf"\b(red|green|blue){_OBJ_SUFFIX_EN}\s+(?:is\s+)?(?:in\s+the\s+)?(?:middle|center)\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        re.compile(r"\b(?:middle|center)\s*(?:is|:)\s*(?:the\s+)?(red|green|blue)\b", re.IGNORECASE),
        1,
    ),
    (
        re.compile(
            rf"\b(red|green|blue){_OBJ_SUFFIX_EN}\s+(?:is\s+)?"
            r"(?:at\s+the\s+|on\s+the\s+|on\s+)?top\b(?!\s+of\b)",
            re.IGNORECASE,
        ),
        2,
    ),
    (
        re.compile(r"\btop\s*(?:is|:)\s*(?:the\s+)?(red|green|blue)\b", re.IGNORECASE),
        2,
    ),
)


def validate_order(order: tuple[str, ...] | list[str]) -> tuple[str, str, str]:
    """Validate and normalize a (bottom, middle, top) cube color ordering."""
    normalized = tuple(str(c).strip().lower() for c in order)
    if len(normalized) != 3 or set(normalized) != set(CUBE_COLORS):
        raise ValueError(f"Expected a permutation of {CUBE_COLORS}, got {order!r}")
    return normalized  # type: ignore[return-value]


def order_to_one_hot(order: tuple[str, str, str]) -> np.ndarray:
    """Encode a stacking order as a 6-dim one-hot vector over ALL_ORDERS."""
    norm = validate_order(order)
    vec = np.zeros(len(ALL_ORDERS), dtype=np.float32)
    vec[ALL_ORDERS.index(norm)] = 1.0
    return vec


def order_to_matrix(order: tuple[str, str, str]) -> np.ndarray:
    """Encode a stacking order as a (3, 3) matrix [bottom/middle/top] x [R, G, B]."""
    norm = validate_order(order)
    mat = np.zeros((3, 3), dtype=np.float32)
    for slot, color in enumerate(norm):
        mat[slot, CUBE_COLORS.index(color)] = 1.0
    return mat


def format_instruction(
    order: tuple[str, str, str],
    language: str = "zh",
    rng: np.random.Generator | None = None,
) -> str:
    """Generate a natural-language stacking instruction for (bottom, middle, top)."""
    bottom, middle, top = validate_order(order)
    lang = language.lower()
    if lang not in {"zh", "en"}:
        raise ValueError(f"Unsupported language {language!r}; expected 'zh' or 'en'")
    templates = _ZH_TEMPLATES if lang == "zh" else _EN_TEMPLATES
    idx = 0 if rng is None else int(rng.integers(0, len(templates)))
    return templates[idx].format(
        b=bottom,
        m=middle,
        t=top,
        b_short=CUBE_ZH_SHORT[bottom],
        m_short=CUBE_ZH_SHORT[middle],
        t_short=CUBE_ZH_SHORT[top],
        b_long=CUBE_ZH_LONG[bottom],
        m_long=CUBE_ZH_LONG[middle],
        t_long=CUBE_ZH_LONG[top],
    )


def _norm_color(token: str) -> str:
    return _TOKEN_TO_COLOR[token.strip().lower()]


def _extract_color_sequence(text: str) -> list[str]:
    found = [_norm_color(m.group(0)) for m in _COLOR_WORD_RE.finditer(text)]
    if found:
        return found
    # Fall back to single-letter shorthands like "RGB", "B-G-R", "g r b".
    letters = re.findall(r"(?<![A-Za-z])[RGBrgb](?![A-Za-z])", text)
    if len(letters) == 3:
        return [_norm_color(ch) for ch in letters]
    compact = re.findall(r"\b([RGBrgb]{3})\b", text)
    if len(compact) == 1:
        return [_norm_color(ch) for ch in compact[0]]
    return []


def _solve_constraints(edges: set[tuple[str, str]], slots: dict[int, str]) -> tuple[str, str, str] | None:
    """Return the unique permutation satisfying all lower->upper edges and slot locks."""
    if not edges and not slots:
        return None
    matches: list[tuple[str, str, str]] = []
    for perm in ALL_ORDERS:
        rank = {color: idx for idx, color in enumerate(perm)}
        if any(perm[slot] != color for slot, color in slots.items()):
            continue
        if any(rank[lower] >= rank[upper] for lower, upper in edges):
            continue
        matches.append(perm)
    if len(matches) == 1:
        return matches[0]
    if len(matches) == 0:
        raise ValueError("Contradictory stacking constraints in instruction")
    return None


def parse_instruction(text: str) -> tuple[str, str, str]:
    """Parse a Chinese or English stacking instruction into (bottom, middle, top).

    Supports explicit bottom-to-top / top-to-bottom orders, slot assignments
    (bottom / middle / top), pairwise spatial relations (above / on top of /
    below), and compact color lists such as ``"红、绿、蓝"`` or ``"RGB"``.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Instruction must be a non-empty string")

    top_down = _TOP_TO_BOTTOM_RE.search(text)
    bottom_up = _BOTTOM_TO_TOP_RE.search(text)
    if top_down and bottom_up:
        raise ValueError(f"Ambiguous stacking direction in instruction: {text!r}")

    cue = top_down or bottom_up
    if cue is not None:
        colors = _extract_color_sequence(text[cue.end() :])
        if len(colors) != 3 or len(set(colors)) != 3:
            colors = _extract_color_sequence(text)
        if len(colors) != 3 or len(set(colors)) != 3:
            raise ValueError(f"Could not parse 3 distinct RGB colors from instruction: {text!r}")
        if top_down is not None:
            colors = list(reversed(colors))
        return validate_order(colors)

    edges: set[tuple[str, str]] = set()
    for pattern, first_is_upper in _REL_PATTERNS:
        for match in pattern.finditer(text):
            c1, c2 = _norm_color(match.group(1)), _norm_color(match.group(2))
            if c1 == c2:
                raise ValueError(f"Self-referential stacking relation for {c1!r} in {text!r}")
            edges.add((c2, c1) if first_is_upper else (c1, c2))

    slots: dict[int, str] = {}
    for pattern, slot_idx in _SLOT_PATTERNS:
        for match in pattern.finditer(text):
            color = _norm_color(match.group(1))
            if slot_idx in slots and slots[slot_idx] != color:
                raise ValueError(f"Conflicting colors for slot {slot_idx} in {text!r}")
            slots[slot_idx] = color

    solved = _solve_constraints(edges, slots)
    if solved is not None:
        return solved
    if edges or slots:
        raise ValueError(f"Incomplete stacking constraints in instruction: {text!r}")

    colors = _extract_color_sequence(text)
    if len(colors) != 3 or len(set(colors)) != 3:
        raise ValueError(f"Could not parse 3 distinct RGB colors from instruction: {text!r}")
    return validate_order(colors)


def sample_cube_poses(
    rng: np.random.Generator | None = None,
    *,
    randomize: bool = True,
    cube_size: float = CUBE_SIZE,
    ground_height: float = 0.0,
    clearance: float = 0.0015,
    x_range: tuple[float, float] = SPAWN_X_RANGE,
    y_range: tuple[float, float] = SPAWN_Y_RANGE,
    yaw_range: tuple[float, float] = SPAWN_YAW_RANGE,
    min_separation: float = MIN_CUBE_SEPARATION,
    max_attempts: int = 500,
) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    """Sample non-overlapping tabletop poses ``(pos_xyz, quat_wxyz)`` for R, G, B cubes."""
    z = ground_height + clearance + cube_size / 2.0
    if not randomize:
        return {
            color: ((DEFAULT_CUBE_XY[color][0], DEFAULT_CUBE_XY[color][1], z), (1.0, 0.0, 0.0, 0.0))
            for color in CUBE_COLORS
        }

    if rng is None:
        rng = np.random.default_rng()

    for _ in range(max_attempts):
        xy_list: list[np.ndarray] = []
        ok = True
        for _color in CUBE_COLORS:
            xy = np.array([rng.uniform(*x_range), rng.uniform(*y_range)], dtype=np.float64)
            if any(np.linalg.norm(xy - prev) < min_separation for prev in xy_list):
                ok = False
                break
            xy_list.append(xy)
        if not ok:
            continue
        poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {}
        for color, xy in zip(CUBE_COLORS, xy_list, strict=True):
            yaw = float(rng.uniform(*yaw_range))
            quat_wxyz = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
            poses[color] = ((float(xy[0]), float(xy[1]), float(z)), quat_wxyz)
        return poses

    raise RuntimeError(
        f"Failed to sample 3 cubes with separation {min_separation} m inside x={x_range}, y={y_range}"
    )


@dataclass(frozen=True)
class StackEvalResult:
    """Structured evaluation snapshot for the RGB cube stacking task."""

    target_order: tuple[str, str, str]
    base_on_table: bool
    stage1_stacked: bool
    stage2_stacked: bool
    all_stacked: bool
    released: bool
    success: bool
    reward: float
    xy_errors_m: tuple[float, float]
    z_errors_m: tuple[float, float]
    tilt_deg: dict[str, float]


def _cube_tilt_deg(quat_wxyz: np.ndarray) -> float:
    """Angle in degrees between world +Z and the closest cube face normal."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    rot = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    # A cube is symmetric under 90-degree rotations: any face normal aligned
    # with world +Z means the cube rests flat on a face.
    cos_align = float(np.clip(np.max(np.abs(rot[2, :])), 0.0, 1.0))
    return float(math.degrees(math.acos(cos_align)))


def _on_table_xy(pos: np.ndarray, margin: float = 0.02) -> bool:
    cx, cy, _ = workcell_geom.TABLE_CENTER
    sx, sy, _ = workcell_geom.TABLE_SIZE
    return (cx - sx / 2 + margin <= pos[0] <= cx + sx / 2 - margin) and (
        cy - sy / 2 + margin <= pos[1] <= cy + sy / 2 - margin
    )


def evaluate_stack(
    poses: dict[
        str,
        tuple[np.ndarray | tuple[float, float, float], np.ndarray | tuple[float, float, float, float]],
    ],
    target_order: tuple[str, str, str],
    *,
    tcp_pos: np.ndarray | tuple[float, float, float] | None = None,
    gripper_gap_m: float | None = None,
    cube_size: float = CUBE_SIZE,
    ground_height: float = 0.0,
    xy_tol: float = DEFAULT_XY_TOL,
    z_tol: float = DEFAULT_Z_TOL,
    tilt_tol_deg: float = DEFAULT_TILT_DEG,
    release_clearance_m: float = DEFAULT_RELEASE_CLEARANCE,
) -> StackEvalResult:
    """Evaluate stacking progress, independent success criterion, and shaped reward."""
    bottom, middle, top = validate_order(target_order)
    positions = {c: np.asarray(poses[c][0], dtype=np.float64) for c in CUBE_COLORS}
    tilts = {c: _cube_tilt_deg(np.asarray(poses[c][1], dtype=np.float64)) for c in CUBE_COLORS}

    p_bot, p_mid, p_top = positions[bottom], positions[middle], positions[top]

    base_z_target = ground_height + cube_size / 2.0
    base_on_table = (
        _on_table_xy(p_bot)
        and abs(float(p_bot[2]) - base_z_target) <= z_tol
        and tilts[bottom] <= tilt_tol_deg
    )

    xy_err_1 = float(np.linalg.norm(p_mid[:2] - p_bot[:2]))
    z_err_1 = abs(float(p_mid[2] - p_bot[2]) - cube_size)
    stage1_stacked = (
        base_on_table and xy_err_1 <= xy_tol and z_err_1 <= z_tol and tilts[middle] <= tilt_tol_deg
    )

    xy_err_2 = float(np.linalg.norm(p_top[:2] - p_mid[:2]))
    z_err_2 = abs(float(p_top[2] - p_mid[2]) - cube_size)
    stage2_stacked = stage1_stacked and xy_err_2 <= xy_tol and z_err_2 <= z_tol and tilts[top] <= tilt_tol_deg

    all_stacked = stage1_stacked and stage2_stacked

    if tcp_pos is None:
        released = True
    else:
        tcp = np.asarray(tcp_pos, dtype=np.float64)
        min_tcp_dist = min(float(np.linalg.norm(tcp - p)) for p in (p_bot, p_mid, p_top))
        is_open = gripper_gap_m is not None and gripper_gap_m >= cube_size + 0.015
        released = (min_tcp_dist >= release_clearance_m) or (is_open and min_tcp_dist >= cube_size * 0.85)

    success = all_stacked and released

    # Dense staged shaping reward in [0, ~8.5] for RL while keeping milestones
    # strictly monotonic: unstacked < stage1 < all_stacked < success.
    target_mid = p_bot + np.array([0.0, 0.0, cube_size])
    target_top = p_mid + np.array([0.0, 0.0, cube_size])
    d_mid = float(np.linalg.norm(p_mid - target_mid))
    d_top = float(np.linalg.norm(p_top - target_top))

    reward = 0.0
    if base_on_table:
        reward += 0.25
    reward += 1.0 - math.tanh(5.0 * d_mid)
    if stage1_stacked:
        reward += 1.5
        reward += 1.0 - math.tanh(5.0 * d_top)
    if all_stacked:
        reward += 2.0
    if success:
        reward += 3.0
    if tcp_pos is not None and not all_stacked:
        active = p_top if stage1_stacked else p_mid
        d_tcp = float(np.linalg.norm(np.asarray(tcp_pos, dtype=np.float64) - active))
        reward += 0.25 * (1.0 - math.tanh(4.0 * d_tcp))

    return StackEvalResult(
        target_order=(bottom, middle, top),
        base_on_table=base_on_table,
        stage1_stacked=stage1_stacked,
        stage2_stacked=stage2_stacked,
        all_stacked=all_stacked,
        released=released,
        success=success,
        reward=float(reward),
        xy_errors_m=(xy_err_1, xy_err_2),
        z_errors_m=(z_err_1, z_err_2),
        tilt_deg=tilts,
    )
