"""LLM function-calling agent driving the UR5 workcell via EEF-pose tools.

Supports OpenAI-compatible Chat Completions APIs (OpenAI, DeepSeek, Qwen,
OpenRouter, vLLM, Ollama) and Google Gemini REST API using only ``requests``.
"""

from __future__ import annotations

import base64
import json
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import requests

from .protocol import get_gemini_tool_declarations, get_openai_tool_schemas

SYSTEM_PROMPT = """You are a precise robotic manipulation controller operating a UR5 arm with a
Robotiq 2F-85 parallel gripper on a tabletop workcell (pure PhysX rigid-body simulation).

Your action space is **absolute world-frame EEF pose + gripper** via tool calls:
- `get_state()`: Read current EEF pose, gripper gap, timing, language instruction,
  and red/green/blue cube poses (`pos`, `yaw_mod90_deg`), plus stacking progress.
- `move_eef_pose(x, y, z, yaw_deg, gripper)`: Move TCP smoothly to world `(x, y, z)` metres
  with top-down wrist yaw `yaw_deg` (degrees, relative to Home). Omit `gripper` to keep current
  gripper state.
- `set_gripper(command, steps)`: Smoothly actuate gripper (`"open"` = -1.0, `"grasp"` = 0.12
  for 45 mm cubes, `"close"` = 0.60).
- `wait_steps(steps)`: Hold pose for N control steps (30 Hz) to settle and confirm stability.
- `go_home()`: Open gripper and return to Home `(0.45, 0.00, 0.25)`.

Physical facts & stacking strategy:
1. Tabletop is `z = 0.0`. Each RGB cube has side `0.045 m`. A cube resting on the table has
   center `z ≈ 0.0225 m`.
2. Parse the language instruction carefully to identify `(bottom, middle, top)` colors.
   Never guess—always call `get_state()` first to read the instruction and live cube poses.
3. To stack `pick_color` onto `base_color`:
   a. Ensure gripper is open (`-1.0`). Move above `pick_color` at
      `(px, py, lift_z)` with `yaw_deg = pick.yaw_mod90_deg`.
      Use `lift_z = 0.145` for the 1st transfer (middle onto bottom) and `lift_z = 0.195`
      for the 2nd transfer (top onto middle).
   b. Descend straight down to grasp height `(px, py, pz + 0.010)` with `yaw_deg = pick.yaw_mod90_deg`
      (the +10 mm clearance keeps the closing Robotiq fingertips clear of the tabletop).
   c. Close gripper with `set_gripper(command="grasp", steps=16)`.
   d. Lift straight up to `(px, py, lift_z)` while keeping gripper closed.
   e. Move horizontally above `base_color` at `(bx, by, max(lift_z, bz + 0.045 + 0.065))`
      with `yaw_deg = base.yaw_mod90_deg`.
   f. Descend gently to place height `(bx, by, bz + 0.045 + 0.010)` with `yaw_deg = base.yaw_mod90_deg`.
   g. Release with `set_gripper(command="open", steps=14)`.
   h. Retreat straight up to `(bx, by, max(lift_z, bz + 0.14))` with gripper open.
4. After placing `middle` onto `bottom`, call `get_state()` to verify `stage1_stacked == true`
   and read the updated live pose of `middle` before placing `top` onto `middle`.
5. After placing `top` onto `middle`, retreat to `(top_x, top_y, 0.25)` with gripper open,
   call `wait_steps(steps=12)`, and check `task_completed == true`.
6. If a move returns `reached=false` or a tool fails, subsequent actions in the same batch
   are skipped. Check the current state and revise the next action.
7. Be concise and issue tool calls directly until `task_completed` is true.
"""


@dataclass
class LlmAgentConfig:
    """Configuration for calling an external or local LLM with EEF-pose tools."""

    provider: str = "openai"  # "openai" or "gemini"
    model: str = ""
    api_key: str = field(default="", repr=False)
    base_url: str = ""
    temperature: float = 0.0
    max_turns: int = 32
    timeout_s: float = 90.0
    include_vision: bool = False
    allow_env_credentials: bool = True

    def resolved(self) -> LlmAgentConfig:
        provider = self.provider.strip().lower()
        if provider not in {"openai", "gemini"}:
            raise ValueError(f"Unsupported provider {self.provider!r}; expected 'openai' or 'gemini'")
        credentials = os.environ if self.allow_env_credentials else {}
        if provider == "gemini":
            api_key = (
                self.api_key or credentials.get("GEMINI_API_KEY", "") or credentials.get("LLM_API_KEY", "")
            )
            model = self.model or os.environ.get("LLM_MODEL", "") or "gemini-2.5-flash"
            base_url = (
                self.base_url
                or os.environ.get("GEMINI_BASE_URL", "")
                or "https://generativelanguage.googleapis.com/v1beta"
            ).rstrip("/")
        else:
            api_key = (
                self.api_key or credentials.get("LLM_API_KEY", "") or credentials.get("OPENAI_API_KEY", "")
            )
            model = (
                self.model
                or os.environ.get("LLM_MODEL", "")
                or os.environ.get("OPENAI_MODEL", "")
                or "gpt-4o-mini"
            )
            base_url = (
                self.base_url
                or os.environ.get("LLM_BASE_URL", "")
                or os.environ.get("OPENAI_BASE_URL", "")
                or "https://api.openai.com/v1"
            ).rstrip("/")
        return LlmAgentConfig(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=self.temperature,
            max_turns=self.max_turns,
            timeout_s=self.timeout_s,
            include_vision=self.include_vision,
            allow_env_credentials=self.allow_env_credentials,
        )


@dataclass
class LlmRunResult:
    """Structured summary of an LLM-driven manipulation episode."""

    success: bool
    turns: int
    tool_calls: int
    final_message: str
    final_state: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)


def _compact_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    """Keep tool outputs informative yet compact for LLM context."""
    state = result.get("state", result) if isinstance(result, dict) else {}
    task = state.get("task", {}) if isinstance(state, dict) else {}
    compact: dict[str, Any] = {}
    for key in (
        "error",
        "reached",
        "steps_taken",
        "pos_error_m",
        "rot_error_rad",
        "gripper_cmd",
        "steps_held",
    ):
        if key in result:
            compact[key] = result[key]
    if "eef_pose" in state:
        compact["eef_pose"] = state["eef_pose"]
    if "gripper" in state:
        compact["gripper"] = state["gripper"]
    if task:
        compact["task"] = {
            "instruction": task.get("instruction"),
            "target_order": task.get("target_order"),
            "stage1_stacked": task.get("stage1_stacked"),
            "stage2_stacked": task.get("stage2_stacked"),
            "all_stacked": task.get("all_stacked"),
            "released": task.get("released"),
            "success": task.get("success"),
            "held_steps": task.get("held_steps"),
            "task_completed": task.get("task_completed"),
            "xy_errors_m": task.get("xy_errors_m"),
            "z_errors_m": task.get("z_errors_m"),
            "cube_poses": {
                c: {
                    "pos": info.get("pos"),
                    "yaw_mod90_deg": info.get("yaw_mod90_deg"),
                }
                for c, info in task.get("cube_poses", {}).items()
            },
        }
    return compact or result


class LlmStackAgent:
    """Tool-calling LLM agent that completes the RGB cube stacking task via EEF pose API."""

    def __init__(
        self,
        robot: Any,
        config: LlmAgentConfig | None = None,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        session: requests.Session | None = None,
    ):
        self.robot = robot
        self.config = (config or LlmAgentConfig()).resolved()
        self._on_event = on_event
        self._session = session or requests.Session()
        if not self.config.allow_env_credentials:
            # Requests can also attach credentials automatically from the server's .netrc.
            self._session.trust_env = False

    def _emit(self, trace: list[dict[str, Any]], event: dict[str, Any]):
        entry = {"ts": round(time.time(), 3), **event}
        trace.append(entry)
        if self._on_event is not None:
            self._on_event(entry)

    def _get_d435_b64(self) -> str | None:
        if not self.config.include_vision:
            return None
        if hasattr(self.robot, "get_camera_jpeg"):
            raw = self.robot.get_camera_jpeg("d435")
            return base64.b64encode(raw).decode("ascii")
        if hasattr(self.robot, "capture_cameras_jpeg"):
            raw = self.robot.capture_cameras_jpeg()["d435"]
            return base64.b64encode(raw).decode("ascii")
        return None

    def _is_completed(self, state: dict[str, Any]) -> bool:
        task = state.get("task", {})
        return task.get("task_completed") is True

    def _dispatch_batch(
        self, calls: list[dict[str, Any]], trace: list[dict[str, Any]], turn: int
    ) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
        """Report every requested tool, without executing motions after a failed approach."""
        failed = False
        for call in calls:
            name = call["name"]
            raw_args = call.get("arguments", call.get("args", {}))
            state = {}
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be an object")
                if failed and name != "get_state":
                    compact = {"error": "Skipped because an earlier action in this batch failed"}
                else:
                    self._emit(trace, {"type": "tool_call", "turn": turn, "name": name, "arguments": args})
                    result = self.robot.dispatch_tool(name, args)
                    compact = _compact_tool_result(result)
                    state = result.get("state", result)
                    if "error" in compact or compact.get("reached") is False:
                        failed = True
            except Exception as exc:
                compact = {"error": str(exc)}
                failed = True
            self._emit(trace, {"type": "tool_result", "turn": turn, "name": name, "result": compact})
            yield name, compact, state

    def _call_openai(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        url = f"{self.config.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "tools": get_openai_tool_schemas(),
            "tool_choice": "auto",
            "temperature": self.config.temperature,
        }
        resp = self._session.post(url, headers=headers, json=payload, timeout=self.config.timeout_s)
        resp.raise_for_status()
        return resp.json()

    def _call_gemini(self, contents: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.config.api_key:
            raise ValueError("GEMINI_API_KEY is required for provider='gemini'")
        url = f"{self.config.base_url}/models/{self.config.model}:generateContent"
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": contents,
            "tools": [{"functionDeclarations": get_gemini_tool_declarations()}],
            "generationConfig": {"temperature": self.config.temperature},
        }
        resp = self._session.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": self.config.api_key},
            json=payload,
            timeout=self.config.timeout_s,
            # Requests preserves custom headers on redirects, even across origins.
            allow_redirects=False,
        )
        resp.raise_for_status()
        return resp.json()

    def run(self, user_prompt: str | None = None) -> LlmRunResult:
        """Execute a full multi-turn LLM tool-calling loop until task completion."""
        if not self.config.api_key and not any(
            host in self.config.base_url for host in ("127.0.0.1", "localhost")
        ):
            if not self.config.allow_env_credentials:
                raise ValueError("Enter an API key for the custom base URL.")
            raise ValueError(
                f"Missing API key for provider={self.config.provider!r} ({self.config.base_url}). "
                "Set OPENAI_API_KEY / LLM_API_KEY (or GEMINI_API_KEY for provider='gemini')."
            )

        trace: list[dict[str, Any]] = []
        prompt_text = user_prompt or (
            "Please inspect the current tabletop scene with get_state(), understand the language "
            "instruction, and use EEF-pose & gripper tools to stack the three RGB cubes in the "
            "requested bottom-to-top order until task_completed is true."
        )
        self._emit(
            trace,
            {
                "type": "start",
                "provider": self.config.provider,
                "model": self.config.model,
                "prompt": prompt_text,
            },
        )
        if self.config.provider == "gemini":
            return self._run_gemini(prompt_text, trace)
        return self._run_openai(prompt_text, trace)

    def _run_openai(self, prompt_text: str, trace: list[dict[str, Any]]) -> LlmRunResult:
        user_content: Any = prompt_text
        img_b64 = self._get_d435_b64()
        if img_b64 is not None:
            user_content = [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        total_tool_calls = 0
        final_message = ""
        last_state: dict[str, Any] = {}

        for turn in range(1, self.config.max_turns + 1):
            data = self._call_openai(messages)
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []
            messages.append(msg)

            if content:
                final_message = content
                self._emit(trace, {"type": "assistant", "turn": turn, "content": content})

            if not tool_calls:
                last_state = self.robot.get_state()
                done = self._is_completed(last_state)
                self._emit(trace, {"type": "finish", "turn": turn, "success": done})
                return LlmRunResult(
                    success=done,
                    turns=turn,
                    tool_calls=total_tool_calls,
                    final_message=final_message,
                    final_state=last_state,
                    trace=trace,
                )

            results = self._dispatch_batch([call["function"] for call in tool_calls], trace, turn)
            for call, (name, compact, last_state) in zip(tool_calls, results, strict=True):
                total_tool_calls += 1
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": name,
                        "content": json.dumps(compact, ensure_ascii=False),
                    }
                )
                if last_state and self._is_completed(last_state):
                    self._emit(trace, {"type": "finish", "turn": turn, "success": True})
                    return LlmRunResult(
                        success=True,
                        turns=turn,
                        tool_calls=total_tool_calls,
                        final_message=final_message or "Task completed.",
                        final_state=last_state,
                        trace=trace,
                    )

        last_state = self.robot.get_state()
        done = self._is_completed(last_state)
        self._emit(trace, {"type": "finish", "turn": self.config.max_turns, "success": done})
        return LlmRunResult(
            success=done,
            turns=self.config.max_turns,
            tool_calls=total_tool_calls,
            final_message=final_message or "Reached max_turns.",
            final_state=last_state,
            trace=trace,
        )

    def _run_gemini(self, prompt_text: str, trace: list[dict[str, Any]]) -> LlmRunResult:
        user_parts: list[dict[str, Any]] = [{"text": prompt_text}]
        img_b64 = self._get_d435_b64()
        if img_b64 is not None:
            user_parts.append({"inlineData": {"mimeType": "image/jpeg", "data": img_b64}})
        contents: list[dict[str, Any]] = [{"role": "user", "parts": user_parts}]

        total_tool_calls = 0
        final_message = ""
        last_state: dict[str, Any] = {}

        for turn in range(1, self.config.max_turns + 1):
            data = self._call_gemini(contents)
            cand_content = data["candidates"][0]["content"]
            parts = cand_content.get("parts") or []
            contents.append(cand_content)

            fn_calls = []
            for part in parts:
                if "text" in part and part["text"]:
                    final_message = part["text"]
                    self._emit(trace, {"type": "assistant", "turn": turn, "content": part["text"]})
                if "functionCall" in part:
                    fn_calls.append(part["functionCall"])

            if not fn_calls:
                last_state = self.robot.get_state()
                done = self._is_completed(last_state)
                self._emit(trace, {"type": "finish", "turn": turn, "success": done})
                return LlmRunResult(
                    success=done,
                    turns=turn,
                    tool_calls=total_tool_calls,
                    final_message=final_message,
                    final_state=last_state,
                    trace=trace,
                )

            response_parts = []
            for name, compact, last_state in self._dispatch_batch(fn_calls, trace, turn):
                total_tool_calls += 1
                response_parts.append({"functionResponse": {"name": name, "response": compact}})
                if last_state and self._is_completed(last_state):
                    self._emit(trace, {"type": "finish", "turn": turn, "success": True})
                    return LlmRunResult(
                        success=True,
                        turns=turn,
                        tool_calls=total_tool_calls,
                        final_message=final_message or "Task completed.",
                        final_state=last_state,
                        trace=trace,
                    )
            contents.append({"role": "user", "parts": response_parts})

        last_state = self.robot.get_state()
        done = self._is_completed(last_state)
        self._emit(trace, {"type": "finish", "turn": self.config.max_turns, "success": done})
        return LlmRunResult(
            success=done,
            turns=self.config.max_turns,
            tool_calls=total_tool_calls,
            final_message=final_message or "Reached max_turns.",
            final_state=last_state,
            trace=trace,
        )
