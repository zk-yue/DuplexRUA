"""Incremental line-by-line streaming parser for RUA robot commands.

Tokens streamed from the VLM
are parsed immediately as each newline arrives so robot motions begin without
waiting for the full model response to finish.
"""

from __future__ import annotations

import math
import re
import shlex
from typing import Any

from .commands import PLANE_Z_PRESETS, clamp_eef_position, resolve_gripper_command, resolve_plane_z
from .types import RuaCommand

_PREFIX_RE = re.compile(r"^(?:[-*•>]+\s*|\d+[.)]\s+|`+)")
_VERB_ALIASES: dict[str, str] = {
    "goto_pixel": "goto_pixel",
    "pixel": "goto_pixel",
    "click_pixel": "goto_pixel",
    "move_pixel": "goto_pixel",
    "pick_pixel": "pick_pixel",
    "pick": "pick_pixel",
    "place_pixel": "place_pixel",
    "place": "place_pixel",
    "drop_pixel": "drop_pixel",
    "drop": "drop_pixel",
    "move": "move",
    "move_eef": "move",
    "move_eef_pose": "move",
    "move_delta": "move_delta",
    "delta": "move_delta",
    "jog": "move_delta",
    "grip": "grip",
    "gripper": "grip",
    "set_gripper": "grip",
    "home": "home",
    "go_home": "home",
    "wait": "wait",
    "sleep": "wait",
    "say": "say",
    "reply": "say",
    "escalate": "escalate",
    "plan": "escalate",
    "done": "done",
    "finish": "done",
    "noop": "noop",
}


def _clean_line(raw: str) -> str:
    s = raw.strip()
    for a, b in (("“", '"'), ("”", '"'), ("„", '"'), ("‘", "'"), ("’", "'")):
        s = s.replace(a, b)
    s = _PREFIX_RE.sub("", s).strip()
    while s.endswith("`"):
        s = s[:-1].strip()
    return s


def _strip_comment(line: str) -> str:
    in_quote: str | None = None
    for idx, ch in enumerate(line):
        if in_quote:
            if ch == in_quote and (idx == 0 or line[idx - 1] != "\\"):
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line


def _unquote(s: str) -> str:
    t = s.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'"):
        return t[1:-1].replace('\\"', '"').replace("\\'", "'")
    return t


def _parse_kv_and_pos(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
    pos: list[str] = []
    kv: dict[str, str] = {}
    for tok in tokens:
        cleaned = tok.strip(",;")
        if not cleaned:
            continue
        if "=" in cleaned:
            k, v = cleaned.split("=", 1)
            kv[k.strip().lower()] = v.strip().strip(",;")
        else:
            pos.append(cleaned.strip("()[]"))
    return pos, kv


def _finite_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite number: {raw!r}")
    return val


def parse_rua_action_line(raw_line: str) -> RuaCommand | None:
    """Parse one plain-text RUA command line into a ``RuaCommand``, or ``None`` if ignored."""
    cleaned = _strip_comment(_clean_line(raw_line))
    if not cleaned or cleaned.startswith("```"):
        return None

    parts = cleaned.split(None, 1)
    raw_verb = parts[0].strip().lower().rstrip(":")
    verb = _VERB_ALIASES.get(raw_verb)
    if verb is None:
        return None
    rest = parts[1].strip() if len(parts) > 1 else ""

    if verb in ("say", "done", "escalate"):
        text = _unquote(rest) if rest else ""
        return RuaCommand(verb=verb, args={"text": text}, raw=cleaned)

    if verb in ("home", "noop"):
        return RuaCommand(verb=verb, args={}, raw=cleaned)

    try:
        tokens = shlex.split(rest) if rest else []
    except ValueError:
        tokens = rest.split()
    pos, kv = _parse_kv_and_pos(tokens)

    try:
        if verb == "wait":
            ms_raw = kv.get("ms") or (pos[0] if pos else "500")
            ms = max(50, min(int(round(_finite_float(ms_raw))), 5000))
            return RuaCommand(verb="wait", args={"ms": ms}, raw=cleaned)

        if verb == "grip":
            # A truncated stream must never implicitly release a held object.
            cmd_raw = kv.get("command") or kv.get("cmd") or kv.get("grip") or (pos[0] if pos else None)
            if not cmd_raw:
                return None
            cmd_val = resolve_gripper_command(cmd_raw)
            steps_raw = kv.get("steps") or (pos[1] if len(pos) > 1 else "16")
            steps = max(4, min(int(round(_finite_float(steps_raw))), 48))
            return RuaCommand(verb="grip", args={"command": cmd_val, "steps": steps}, raw=cleaned)

        if verb in ("goto_pixel", "pick_pixel", "place_pixel", "drop_pixel"):
            u_raw = kv.get("u") or kv.get("x") or (pos[0] if len(pos) > 0 else None)
            v_raw = kv.get("v") or kv.get("y") or (pos[1] if len(pos) > 1 else None)
            if u_raw is None or v_raw is None:
                return None
            u = min(max(_finite_float(u_raw), 0.0), 640.0)
            v = min(max(_finite_float(v_raw), 0.0), 480.0)
            default_plane = "table" if verb == "drop_pixel" else "top"
            plane_spec = kv.get("plane") or kv.get("plane_z") or default_plane
            plane_z = resolve_plane_z(plane_spec)
            args: dict[str, Any] = {"u": round(u, 1), "v": round(v, 1), "plane_z": plane_z}
            if plane_spec in PLANE_Z_PRESETS:
                args["plane"] = plane_spec
            if verb == "goto_pixel":
                z_raw = kv.get("z") or (pos[2] if len(pos) > 2 else "0.145")
                args["z"] = _finite_float(z_raw)
            elif "z" in kv:
                args["z"] = _finite_float(kv["z"])
            if "yaw" in kv or "yaw_deg" in kv:
                args["yaw_deg"] = _finite_float(kv.get("yaw") or kv["yaw_deg"])
            if "grip" in kv or "gripper" in kv:
                args["gripper"] = resolve_gripper_command(kv.get("grip") or kv["gripper"])
            return RuaCommand(verb=verb, args=args, raw=cleaned)

        if verb == "move":
            x_raw = kv.get("x") or (pos[0] if len(pos) > 0 else None)
            y_raw = kv.get("y") or (pos[1] if len(pos) > 1 else None)
            z_raw = kv.get("z") or (pos[2] if len(pos) > 2 else None)
            if x_raw is None or y_raw is None or z_raw is None:
                return None
            cx, cy, cz = clamp_eef_position(
                (_finite_float(x_raw), _finite_float(y_raw), _finite_float(z_raw))
            )
            args = {"x": round(cx, 5), "y": round(cy, 5), "z": round(cz, 5)}
            r_raw = kv.get("roll") or kv.get("roll_deg") or (pos[3] if len(pos) > 3 else None)
            p_raw = kv.get("pitch") or kv.get("pitch_deg") or (pos[4] if len(pos) > 4 else None)
            y_ang_raw = kv.get("yaw") or kv.get("yaw_deg") or (pos[5] if len(pos) > 5 else None)
            if r_raw is not None:
                args["roll_deg"] = round(_finite_float(r_raw), 2)
            if p_raw is not None:
                args["pitch_deg"] = round(_finite_float(p_raw), 2)
            if y_ang_raw is not None:
                args["yaw_deg"] = round(_finite_float(y_ang_raw), 2)
            if "grip" in kv or "gripper" in kv:
                args["gripper"] = resolve_gripper_command(kv.get("grip") or kv["gripper"])
            return RuaCommand(verb="move", args=args, raw=cleaned)

        if verb == "move_delta":
            dr_raw = (
                kv.get("droll") or kv.get("droll_deg") or kv.get("dr") or (pos[3] if len(pos) > 3 else None)
            )
            dp_raw = (
                kv.get("dpitch") or kv.get("dpitch_deg") or kv.get("dp") or (pos[4] if len(pos) > 4 else None)
            )
            dy_raw = (
                kv.get("dyaw") or kv.get("dyaw_deg") or kv.get("dyaw_d") or (pos[5] if len(pos) > 5 else None)
            )
            # A bare verb or unknown key must not silently become a zero-motion command.
            if not pos and not any((kv.get("dx"), kv.get("dy"), kv.get("dz"), dr_raw, dp_raw, dy_raw)):
                return None
            if len(pos) > 6:
                return None
            dx = _finite_float(kv.get("dx") or (pos[0] if len(pos) > 0 else "0"))
            dy = _finite_float(kv.get("dy") or (pos[1] if len(pos) > 1 else "0"))
            dz = _finite_float(kv.get("dz") or (pos[2] if len(pos) > 2 else "0"))
            dx = min(max(dx, -0.25), 0.25)
            dy = min(max(dy, -0.25), 0.25)
            dz = min(max(dz, -0.25), 0.25)
            args = {"dx": round(dx, 5), "dy": round(dy, 5), "dz": round(dz, 5)}
            if dr_raw is not None:
                args["droll_deg"] = round(min(max(_finite_float(dr_raw), -25.0), 25.0), 2)
            if dp_raw is not None:
                args["dpitch_deg"] = round(min(max(_finite_float(dp_raw), -25.0), 25.0), 2)
            if dy_raw is not None:
                args["dyaw_deg"] = round(min(max(_finite_float(dy_raw), -25.0), 25.0), 2)
            if "grip" in kv or "gripper" in kv:
                args["gripper"] = resolve_gripper_command(kv.get("grip") or kv["gripper"])
            return RuaCommand(verb="move_delta", args=args, raw=cleaned)
    except (ValueError, KeyError):
        return None
    return None


class RuaLineParser:
    """Yield complete commands. In strict mode the first bad line ends this response's batch."""

    def __init__(self, *, stop_on_error: bool = False) -> None:
        self._buf = ""
        self._stop_on_error = stop_on_error
        self.invalid = False

    def feed(self, delta: str) -> list[RuaCommand]:
        if not delta or self.invalid:
            return []
        self._buf += delta
        out: list[RuaCommand] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cmd = parse_rua_action_line(line)
            if cmd is not None:
                out.append(cmd)
            elif self._stop_on_error:
                # Never recover apparent commands from inside a plan or malformed JSON.
                self.invalid = True
                self._buf = ""
                break
        return out

    def flush(self) -> list[RuaCommand]:
        return self.feed("\n") if self._buf else []
