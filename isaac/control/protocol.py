"""Pure-Python EEF-pose control protocol, tool schemas and HTTP client.

Zero Isaac Sim, USD, or GPU imports so protocol validation, tool definitions,
and HTTP client/server behavior can be unit-tested offline.
"""

from __future__ import annotations

import math
from typing import Any

import requests

from duplex_rua.commands import (
    CUBE_SIZE,
    EEF_WORKSPACE_LIMITS,
    GRIPPER_PRESETS,
    clamp_eef_position,
    resolve_gripper_command,
)

__all__ = [
    "EEF_WORKSPACE_LIMITS",
    "GRIPPER_PRESETS",
    "EefPoseClient",
    "clamp_eef_position",
    "get_gemini_tool_declarations",
    "get_openai_tool_schemas",
    "normalize_quat_wxyz",
    "resolve_gripper_command",
]


def normalize_quat_wxyz(quat: list[float] | tuple[float, ...]) -> tuple[float, float, float, float]:
    """Validate a wrist target before converting to the simulator's float32 tensors."""
    if not isinstance(quat, (tuple, list)) or len(quat) != 4:
        raise ValueError("Expected four quaternion components [w, x, y, z]")
    w, x, y, z = (float(v) for v in quat)
    norm = math.hypot(w, x, y, z)
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError("Wrist quaternion must have finite, nonzero norm")
    return w / norm, x / norm, y / norm, z / norm


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI-compatible function-calling tool schemas for EEF pose control."""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_state",
                "description": (
                    "Read the current UR5 EEF pose (position, quat_wxyz, yaw_deg), gripper state, "
                    "simulation timing, language instruction, cube poses (red/green/blue pos and "
                    "yaw_mod90_deg), and stacking evaluation progress."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "move_eef_pose",
                "description": (
                    "Move the robot end-effector TCP to an absolute world-frame EEF pose "
                    "(x, y, z) in metres with optional top-down yaw_deg (degrees around world +Z) "
                    "or full quat_wxyz [w, x, y, z], and optional gripper command. "
                    f"Tabletop is z=0, cube side is {CUBE_SIZE:.3f} m, command bounds are "
                    f"x in {list(EEF_WORKSPACE_LIMITS['x'])}, y in {list(EEF_WORKSPACE_LIMITS['y'])}, "
                    f"z in {list(EEF_WORKSPACE_LIMITS['z'])}."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "number", "description": "Target TCP X in metres (0.30 to 0.68)."},
                        "y": {"type": "number", "description": "Target TCP Y in metres (-0.35 to 0.35)."},
                        "z": {"type": "number", "description": "Target TCP Z in metres (0.020 to 0.34)."},
                        "yaw_deg": {
                            "type": "number",
                            "description": (
                                "Optional top-down wrist yaw in degrees relative to Home orientation "
                                "(e.g. cube's yaw_mod90_deg in [-45, 45]). Omit to keep current yaw."
                            ),
                        },
                        "quat_wxyz": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                            "description": "Optional explicit target wrist quaternion [w, x, y, z].",
                        },
                        "gripper": {
                            "type": "number",
                            "description": (
                                "Optional gripper command in [-1.0, 1.0] (-1.0 open, 0.12 grasp 45mm cube). "
                                "Omit to keep current gripper state."
                            ),
                        },
                    },
                    "required": ["x", "y", "z"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_gripper",
                "description": (
                    "Smoothly open or close the Robotiq 2F-85 gripper while holding the current EEF pose. "
                    "Use 'open' (-1.0), 'grasp' (0.12, ideal for 45 mm cubes), 'close' (0.60), "
                    "or a float in [-1.0, 1.0]."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": (
                                "Preset ('open', 'grasp', 'close') or numeric string in [-1.0, 1.0]."
                            ),
                        },
                        "steps": {
                            "type": "integer",
                            "description": "Number of control steps for smooth motion (default 18).",
                        },
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "go_home",
                "description": (
                    "Open the gripper and return the end-effector safely to Home (0.45, 0.00, 0.25)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "wait_steps",
                "description": (
                    "Hold the current EEF pose and gripper command for N control steps (30 Hz) "
                    "to let stacked cubes settle and verify task_completed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "steps": {
                            "type": "integer",
                            "description": "Number of 30 Hz control steps to hold (1 to 60, default 12).",
                        },
                    },
                    "required": [],
                },
            },
        },
    ]


def get_gemini_tool_declarations() -> list[dict[str, Any]]:
    """Convert tool schemas into Google Gemini REST API functionDeclarations format."""
    declarations = []
    for tool in get_openai_tool_schemas():
        fn = tool["function"]
        params = dict(fn["parameters"])
        declarations.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "parameters": params,
            }
        )
    return declarations


class EefPoseClient:
    """HTTP client for the running EEF-pose robot control server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        # Bypass local HTTP proxy for loopback robot API calls.
        self._session.trust_env = False

    def _get(self, path: str) -> dict[str, Any]:
        resp = self._session.get(f"{self.base_url}{path}", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self._session.post(f"{self.base_url}{path}", json=payload or {}, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_state(self) -> dict[str, Any]:
        return self._get("/api/state")

    def get_camera_jpeg(self, camera: str = "d435") -> bytes:
        resp = self._session.get(f"{self.base_url}/api/camera/{camera}.jpg", timeout=self.timeout)
        resp.raise_for_status()
        return resp.content

    def move_eef_pose(
        self,
        x: float,
        y: float,
        z: float,
        *,
        yaw_deg: float | None = None,
        quat_wxyz: list[float] | tuple[float, float, float, float] | None = None,
        gripper: float | str | None = None,
        max_steps: int = 160,
        pos_tol: float = 0.003,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "x": x,
            "y": y,
            "z": z,
            "max_steps": max_steps,
            "pos_tol": pos_tol,
        }
        if yaw_deg is not None:
            payload["yaw_deg"] = yaw_deg
        if quat_wxyz is not None:
            payload["quat_wxyz"] = list(quat_wxyz)
        if gripper is not None:
            payload["gripper"] = gripper
        return self._post("/api/move_eef_pose", payload)

    def move_eef_delta(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        dyaw_deg: float = 0.0,
        gripper: float | str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"dx": dx, "dy": dy, "dz": dz, "dyaw_deg": dyaw_deg}
        if gripper is not None:
            payload["gripper"] = gripper
        return self._post("/api/move_eef_delta", payload)

    def set_gripper(self, command: float | str, steps: int = 18) -> dict[str, Any]:
        return self._post("/api/set_gripper", {"command": command, "steps": steps})

    def go_home(self) -> dict[str, Any]:
        return self._post("/api/go_home")

    def wait_steps(self, steps: int = 12) -> dict[str, Any]:
        return self._post("/api/wait_steps", {"steps": steps})

    def reset_scene(
        self,
        *,
        instruction: str | None = None,
        order: list[str] | tuple[str, str, str] | None = None,
        seed: int | None = None,
        randomize_cubes: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if instruction is not None:
            payload["instruction"] = instruction
        if order is not None:
            payload["order"] = list(order)
        if seed is not None:
            payload["seed"] = seed
        if randomize_cubes is not None:
            payload["randomize_cubes"] = randomize_cubes
        return self._post("/api/reset", payload)

    def dispatch_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch an LLM tool call by name over HTTP."""
        args = dict(arguments or {})
        if name == "get_state":
            return self.get_state()
        if name == "move_eef_pose":
            return self.move_eef_pose(
                x=float(args["x"]),
                y=float(args["y"]),
                z=float(args["z"]),
                yaw_deg=float(args["yaw_deg"]) if args.get("yaw_deg") is not None else None,
                quat_wxyz=args.get("quat_wxyz"),
                gripper=args.get("gripper"),
            )
        if name == "set_gripper":
            return self.set_gripper(
                command=args["command"],
                steps=int(args.get("steps", 18)),
            )
        if name == "go_home":
            return self.go_home()
        if name == "wait_steps":
            return self.wait_steps(steps=int(args.get("steps", 12)))
        if name == "reset_scene":
            return self.reset_scene(
                instruction=args.get("instruction"),
                order=args.get("order"),
                seed=args.get("seed"),
                randomize_cubes=args.get("randomize_cubes"),
            )
        raise ValueError(f"Unknown robot tool: {name!r}")
