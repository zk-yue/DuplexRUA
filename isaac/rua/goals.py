"""Offline / benchmark goal evaluator for dynamic RUA manipulation commands.

IMPORTANT: Evaluation functions here consume ground-truth simulator poses ONLY
for offline scoring, dashboard status badges, and automated test assertions.
Their outputs are NEVER passed to the vision-only RUA agent prompt.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from duplex_rua.commands import is_home_command
from isaac.tasks.conveyor_pick_spec import (
    CONVEYOR_HEIGHT,
    DEFAULT_BELT_SPEED,
    evaluate_conveyor_pick,
)
from isaac.tasks.rgb_stack_spec import (
    CUBE_COLORS,
    CUBE_SIZE,
    DEFAULT_RELEASE_CLEARANCE,
    DEFAULT_TILT_DEG,
    DEFAULT_XY_TOL,
    DEFAULT_Z_TOL,
    TASK_HOME_TCP,
    evaluate_stack,
    parse_instruction,
)

_COLOR_TOKEN = r"(?:红色|红块|红方块|红|绿色|绿块|绿方块|绿|蓝色|蓝块|蓝方块|蓝|red|green|blue)"
_OBJ_ZH = r"(?:色)?(?:小)?(?:正方(?:形|体))?(?:物块|方块|木块|块)?"
_OBJ_EN = r"(?:\s+(?:cube|block))?"

_TOKEN_MAP = {
    "红": "red",
    "红色": "red",
    "红块": "red",
    "红方块": "red",
    "red": "red",
    "绿": "green",
    "绿色": "green",
    "绿块": "green",
    "绿方块": "green",
    "green": "green",
    "蓝": "blue",
    "蓝色": "blue",
    "蓝块": "blue",
    "蓝方块": "blue",
    "blue": "blue",
}

_PAIR_PATTERNS: tuple[tuple[re.Pattern[str], bool], ...] = (
    (
        re.compile(
            rf"(?:把|将)?\s*({_COLOR_TOKEN}){_OBJ_ZH}\s*(?:放|摆|叠|堆|置|落)[在到]?\s*"
            rf"({_COLOR_TOKEN}){_OBJ_ZH}\s*(?:的)?(?:正)?(?:上面|上边|上方|顶上|顶部|上)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            rf"\b(?:put|place|stack)\s+(?:the\s+)?(red|green|blue){_OBJ_EN}\s+"
            rf"(?:on\s+top\s+of|onto|on|above|over)\s+(?:the\s+)?(red|green|blue){_OBJ_EN}\b",
            re.IGNORECASE,
        ),
        True,
    ),
)

_UNSTACK_RE = re.compile(
    r"(?:所有|全部|三个).{0,6}(?:放回|放到|平放|摊开).{0,4}(?:桌面|桌上|桌子)"
    r"|\b(?:unstack|place\s+all\s+cubes?\s+(?:back\s+)?on(?:to)?\s+(?:the\s+)?table)\b",
    re.IGNORECASE,
)
_CONVEYOR_PICK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"(?:抓(?:取|起|住)?|夹(?:取|起|住)?|拿(?:取|起)?|捡(?:起)?|拦截|把|将)"
        rf".{{0,10}}?({_COLOR_TOKEN}){_OBJ_ZH}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"({_COLOR_TOKEN}){_OBJ_ZH}.{{0,8}}?(?:抓(?:取|起)?|夹(?:取|起)?|放到放置区|放入放置区|放进放置区)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:pick|grasp|grab|catch|intercept|take)\s+(?:up\s+)?(?:the\s+)?"
        rf"(red|green|blue){_OBJ_EN}\b",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class ParsedRuaGoal:
    """Structured interpretation of a RUA goal for benchmark evaluation only."""

    kind: str  # "pair_on" | "stack3" | "conveyor_pick" | "unstack_all" | "home" | "freeform"
    raw: str
    upper: str | None = None
    lower: str | None = None
    order: tuple[str, str, str] | None = None
    target_color: str | None = None


@dataclass(frozen=True)
class RuaGoalEval:
    """Benchmark evaluation snapshot for the current RUA goal."""

    kind: str
    completed: bool
    summary: str
    metrics: dict[str, Any]


def parse_rua_goal(text: str) -> ParsedRuaGoal:
    """Parse a RUA natural-language command into a structured benchmark goal."""
    raw = text.strip()
    if not raw:
        return ParsedRuaGoal(kind="freeform", raw=raw)

    # Check 3-cube full-stack specification first (only matches when all 3 distinct colors appear).
    try:
        order = parse_instruction(raw)
        return ParsedRuaGoal(kind="stack3", raw=raw, order=order)
    except ValueError:
        pass

    for pat, first_is_upper in _PAIR_PATTERNS:
        m = pat.search(raw)
        if m:
            c1 = _TOKEN_MAP[m.group(1).lower()]
            c2 = _TOKEN_MAP[m.group(2).lower()]
            if c1 != c2:
                upper, lower = (c1, c2) if first_is_upper else (c2, c1)
                return ParsedRuaGoal(kind="pair_on", raw=raw, upper=upper, lower=lower)

    if _UNSTACK_RE.search(raw):
        return ParsedRuaGoal(kind="unstack_all", raw=raw)

    if is_home_command(raw):
        return ParsedRuaGoal(kind="home", raw=raw)

    for pat in _CONVEYOR_PICK_PATTERNS:
        m = pat.search(raw)
        if m:
            color = _TOKEN_MAP[m.group(1).lower()]
            return ParsedRuaGoal(kind="conveyor_pick", raw=raw, target_color=color)

    return ParsedRuaGoal(kind="freeform", raw=raw)


def _cube_tilt_deg(quat_wxyz: np.ndarray) -> float:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    rot = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    # Smallest angle between any cube face normal (+/- X, +/- Y, +/- Z) and world +Z.
    max_align = float(np.max(np.abs(rot[2, :])))
    return math.degrees(math.acos(min(1.0, max(0.0, max_align))))


def detect_held_cube(
    cube_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    tcp_pos: tuple[float, float, float] | np.ndarray,
    gripper_gap_m: float,
    *,
    cube_size: float = CUBE_SIZE,
) -> str | None:
    """Oracle benchmark helper: infer which cube (if any) is currently grasped between fingers.

    Used strictly for experiment triggers (e.g. ``on_grasp`` auto-switch benchmark)
    and post-run metrics; NEVER sent to the vision-only LLM prompt.
    """
    if gripper_gap_m > cube_size + 0.015:
        return None
    tcp = np.asarray(tcp_pos, dtype=np.float64)
    best_color: str | None = None
    best_dist = 0.042
    for color, (pos, _) in cube_poses.items():
        p = np.asarray(pos, dtype=np.float64)
        dist = float(np.linalg.norm(p - tcp))
        if dist < best_dist and p[2] > cube_size * 0.5 + 0.012:
            best_dist = dist
            best_color = color
    return best_color


def evaluate_rua_goal(
    goal_text: str,
    cube_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    tcp_pos: tuple[float, float, float] | np.ndarray,
    gripper_gap_m: float,
    cube_size: float = CUBE_SIZE,
    ground_height: float = 0.0,
    belt_speed: float = DEFAULT_BELT_SPEED,
    belt_height: float = CONVEYOR_HEIGHT,
) -> RuaGoalEval:
    """Programmatically evaluate whether ``goal_text`` is achieved (benchmark/logging only)."""
    parsed = parse_rua_goal(goal_text)
    tcp = np.asarray(tcp_pos, dtype=np.float64)

    if parsed.kind == "conveyor_pick" and parsed.target_color is not None:
        ev = evaluate_conveyor_pick(
            cube_poses,
            parsed.target_color,
            tcp_pos=tcp,
            gripper_gap_m=gripper_gap_m,
            belt_speed=belt_speed,
            cube_size=cube_size,
            belt_height=belt_height,
            ground_height=ground_height,
        )
        return RuaGoalEval(
            kind="conveyor_pick",
            completed=bool(ev.completed),
            summary=(
                f"conveyor_pick({ev.target_color}): completed={ev.completed} "
                f"held={ev.held} in_drop_zone={ev.in_drop_zone} missed={ev.missed} "
                f"dist_dz={ev.dist_to_drop_zone_m * 100:.1f}cm"
            ),
            metrics={
                "target_color": ev.target_color,
                "on_belt": ev.on_belt,
                "held": ev.held,
                "lifted_off_belt": ev.lifted_off_belt,
                "in_drop_zone": ev.in_drop_zone,
                "released": ev.released,
                "missed": ev.missed,
                "dist_to_drop_zone_m": ev.dist_to_drop_zone_m,
                "target_pos": list(ev.target_pos),
            },
        )

    if parsed.kind == "stack3" and parsed.order is not None:
        res = evaluate_stack(
            cube_poses,
            parsed.order,
            tcp_pos=tcp,
            gripper_gap_m=gripper_gap_m,
            cube_size=cube_size,
            ground_height=ground_height,
        )
        return RuaGoalEval(
            kind="stack3",
            completed=bool(res.success),
            summary=f"stack3 {'->'.join(parsed.order)} success={res.success}",
            metrics={
                "order": list(parsed.order),
                "stage1_stacked": res.stage1_stacked,
                "stage2_stacked": res.stage2_stacked,
                "released": res.released,
                "xy_errors_m": [round(float(v), 4) for v in res.xy_errors_m],
            },
        )

    if parsed.kind == "pair_on" and parsed.upper and parsed.lower:
        u_pos, u_quat = cube_poses[parsed.upper]
        l_pos, l_quat = cube_poses[parsed.lower]
        u_p = np.asarray(u_pos, dtype=np.float64)
        l_p = np.asarray(l_pos, dtype=np.float64)
        xy_err = float(np.linalg.norm(u_p[:2] - l_p[:2]))
        z_target = l_p[2] + cube_size
        z_err = abs(float(u_p[2]) - float(z_target))
        u_tilt = _cube_tilt_deg(u_quat)
        l_tilt = _cube_tilt_deg(l_quat)
        base_on_table = abs(float(l_p[2]) - (ground_height + cube_size * 0.5)) <= DEFAULT_Z_TOL
        stacked = (
            base_on_table
            and xy_err <= DEFAULT_XY_TOL
            and z_err <= DEFAULT_Z_TOL
            and u_tilt <= DEFAULT_TILT_DEG
            and l_tilt <= DEFAULT_TILT_DEG
        )
        released = (
            gripper_gap_m >= cube_size + 0.015
            and float(np.linalg.norm(tcp - u_p)) >= DEFAULT_RELEASE_CLEARANCE
        )
        # Ensure the third cube is not still held in mid-air if we switched away from it.
        other_colors = [c for c in CUBE_COLORS if c not in (parsed.upper, parsed.lower)]
        other_on_table = all(
            abs(float(np.asarray(cube_poses[c][0])[2]) - (ground_height + cube_size * 0.5)) <= 0.015
            for c in other_colors
        )
        ok = bool(stacked and released and other_on_table)
        return RuaGoalEval(
            kind="pair_on",
            completed=ok,
            summary=(
                f"{parsed.upper}_on_{parsed.lower}: stacked={stacked} released={released} "
                f"other_on_table={other_on_table} xy_err={xy_err * 1000:.1f}mm"
            ),
            metrics={
                "upper": parsed.upper,
                "lower": parsed.lower,
                "target_pos": [round(float(v), 4) for v in u_p],
                "stacked": bool(stacked),
                "released": bool(released),
                "other_on_table": other_on_table,
                "xy_err_m": round(xy_err, 4),
                "z_err_m": round(z_err, 4),
                "upper_tilt_deg": round(u_tilt, 2),
            },
        )

    if parsed.kind == "unstack_all":
        z_expected = ground_height + cube_size * 0.5
        all_down = all(
            abs(float(np.asarray(cube_poses[c][0])[2]) - z_expected) <= DEFAULT_Z_TOL
            and _cube_tilt_deg(cube_poses[c][1]) <= DEFAULT_TILT_DEG
            for c in CUBE_COLORS
        )
        released = gripper_gap_m >= cube_size + 0.015
        ok = bool(all_down and released)
        return RuaGoalEval(
            kind="unstack_all",
            completed=ok,
            summary=f"unstack_all: all_on_table={all_down} released={released}",
            metrics={"all_on_table": all_down, "released": released},
        )

    if parsed.kind == "home":
        home_err = float(np.linalg.norm(tcp - np.asarray(TASK_HOME_TCP, dtype=np.float64)))
        ok = bool(home_err <= 0.025 and gripper_gap_m >= cube_size + 0.020)
        return RuaGoalEval(
            kind="home",
            completed=ok,
            summary=f"home: err={home_err * 1000:.1f}mm gap={gripper_gap_m * 1000:.1f}mm",
            metrics={"home_err_m": round(home_err, 4)},
        )

    return RuaGoalEval(
        kind="freeform", completed=False, summary="freeform (visual verifier only)", metrics={}
    )
