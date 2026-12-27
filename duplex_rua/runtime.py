"""DuplexRUA runtime for streaming actions, visual feedback and preemption.

The shared prompts include RGB frames and robot state. Ground-truth
object poses stay in the adapter for scoring and scripted switching triggers.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from .commands import is_home_command
from .delta import DeltaServo, GripRecord, parse_delta_turn
from .history import RuaHistoryStore
from .interfaces import PreemptibleSim, RuaLLM, RuaPlanner, RuaUnderstanding
from .parser import RuaLineParser
from .planning import PlanningMemory, PlanUpdate, ToolState
from .prompts import DELTA_PLANNER_HINT, fast_action_prompt, reflection_prompt
from .types import (
    CONVEYOR_PRESET_COMMANDS,
    DEFAULT_PRESET_COMMANDS,
    RuaActionResult,
    RuaCommand,
    RuaEvent,
    RuaFrameBundle,
    RuaReflection,
    TaskContext,
)
from .understanding import CONTEXT_MAX_AGE_S, UnderstandingState, sample_clip, sample_pass


@dataclass
class RuaRuntimeConfig:
    scene: str = "stack"  # "stack" | "conveyor"
    control_mode: str = "primitive"  # "primitive" | "delta"
    max_steps_per_goal: int = 16
    fast_burst_max_steps: int = 6
    post_action_settle_s: float = 0.15
    reflect_on_done: bool = True
    delta_speed_scale: float = 0.55
    delta_max_step_m: float = 0.12
    delta_min_period_s: float = 0.25
    max_consecutive_invalid_actions: int = 3
    planner_interval_s: float = 3.0
    planner_max_age_s: float = 8.0
    understanding_timeout_s: float | None = None
    understanding_window_s: float = 0.8
    understanding_control_wait_s: float = 0.0
    understanding_mode: Literal["auto", "brief", "replay"] = "auto"

    def __post_init__(self) -> None:
        if not math.isfinite(self.delta_max_step_m) or self.delta_max_step_m <= 0:
            raise ValueError("Delta step limit must be finite and positive")
        if self.understanding_mode not in ("auto", "brief", "replay"):
            raise ValueError("Unknown task understanding mode")
        if not math.isfinite(self.understanding_window_s) or self.understanding_window_s <= 0:
            raise ValueError("Observation window must be finite and positive")
        if self.understanding_timeout_s is not None and (
            not math.isfinite(self.understanding_timeout_s) or self.understanding_timeout_s <= 0
        ):
            raise ValueError("Understanding timeout must be finite and positive when specified")
        if not math.isfinite(self.understanding_control_wait_s) or self.understanding_control_wait_s < 0:
            raise ValueError("Control wait must be finite and nonnegative")
        for value in (self.planner_interval_s, self.planner_max_age_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Planner interval and maximum observation age must be finite and positive")


class RuaRuntime:
    """Async dual-mode streaming & preemptible robot control runtime."""

    def __init__(
        self,
        sim: PreemptibleSim,
        llm: RuaLLM,
        *,
        planner: RuaPlanner | None = None,
        understanding: RuaUnderstanding | None = None,
        history: RuaHistoryStore | None = None,
        cfg: RuaRuntimeConfig | None = None,
    ):
        if planner is llm:
            raise ValueError("The planner needs an independent model session")
        self.sim = sim
        self.llm = llm
        self.history = history or RuaHistoryStore()
        self.cfg = cfg or RuaRuntimeConfig()
        # Older simulation adapters expose the same phases under a conveyor-specific name.
        self._submit_observation_pass = getattr(sim, "submit_observation_pass", None) or getattr(
            sim, "submit_conveyor_pass", None
        )
        if self.cfg.understanding_mode == "replay":
            if understanding is None or not callable(self._submit_observation_pass):
                raise ValueError("Replay requires an understanding session and a repeatable simulator")
        if understanding is not None:
            if understanding is llm or understanding is planner:
                raise ValueError("Task understanding needs an independent model session")
            if self.cfg.understanding_control_wait_s:
                raise ValueError("Control wait and task understanding are mutually exclusive")
        self.understanding = understanding
        self._initial = UnderstandingState(
            0, understanding is not None, replay=self.cfg.understanding_mode == "replay"
        )
        self._fast_needs_reset = False
        self._fast_reset_task: asyncio.Task[None] | None = None
        self._understanding_lock = asyncio.Lock()
        self._understanding_needs_reset = False
        self.planner = planner
        self._planning = PlanningMemory(0, self.cfg.planner_max_age_s)
        self._lifecycle_lock = asyncio.Lock()
        self._planner_lock = asyncio.Lock()
        self._planner_needs_reset = False
        self._background_tasks: set[asyncio.Task[None]] = set()

        self._state: str = "idle"  # idle | running | stopping
        self._goal_epoch: int = 0
        self._current_goal: str | None = None
        self._active_task: asyncio.Task[dict[str, Any]] | None = None
        self._scenario_task: asyncio.Task[dict[str, Any]] | None = None
        self._cancel_event = asyncio.Event()
        self._last_preempt_ms: float | None = None
        self._last_reflection: RuaReflection | None = None
        self._last_say: str = ""
        self._goals_started: int = 0
        self._preemptions: int = 0

        # Live video HUD & VLM update cadence tracking.
        self._phase: str = "待机"
        self._phase_color: str = "idle"
        self._current_action: str = "待机"
        self._vlm_updates: list[dict[str, Any]] = []
        self._vlm_update_count: int = 0
        self._last_vlm_sim_t: float | None = None
        self._last_vlm_interval_s: float | None = None
        self._last_vlm_ttft_ms: float | None = None
        self._switch_info: dict[str, Any] | None = None

        # Per-goal real-time benchmark telemetry (offline metrics only; never sent to LLM).
        self._goal_start_wall: float | None = None
        self._execution_start_wall: float | None = None
        self._execution_latency_ms: float | None = None
        self._goal_start_sim_t: float | None = None
        self._first_action_latency_ms: float | None = None
        self._grasp_sim_t: float | None = None
        self._complete_sim_t: float | None = None
        self._target_missed: bool = False
        self._goal_rtfs: list[float] = []
        self._goal_ttfts_ms: list[float] = []

        self._subscribers: set[asyncio.Queue[RuaEvent]] = set()
        self._recent_events: list[dict[str, Any]] = []
        self._callbacks: list[Callable[[RuaEvent], Awaitable[None] | None]] = []

    def _sim_time_s(self) -> float:
        return float(self.sim.get_proprioception().get("timing", {}).get("sim_time_s", 0.0))

    def _sync_hud(
        self,
        *,
        phase: str | None = None,
        phase_color: str | None = None,
        current_action: str | None = None,
    ) -> None:
        if phase is not None:
            self._phase = phase
        if phase_color is not None:
            self._phase_color = phase_color
        if current_action is not None:
            self._current_action = current_action
        setter = getattr(self.sim, "set_hud_overlay", None)
        if setter is None:
            return
        setter(
            {
                "phase": self._phase,
                "phase_color": self._phase_color,
                "goal": self._current_goal or "等待指令",
                "current_action": self._current_action,
                "model": self.llm.model,
                "vlm_update_count": self._vlm_update_count,
                "last_ttft_ms": self._last_vlm_ttft_ms,
                "last_interval_s": self._last_vlm_interval_s,
                "switch_info": dict(self._switch_info) if self._switch_info else None,
                "update_logs": list(self._vlm_updates[-6:]),
            }
        )

    def _record_vlm_update(
        self,
        *,
        kind: str,
        sim_t: float,
        latency_ms: float | None,
        actions_text: str,
        label: str | None = None,
    ) -> dict[str, Any]:
        interval_s = sim_t if self._last_vlm_sim_t is None else max(0.0, sim_t - self._last_vlm_sim_t)
        self._last_vlm_sim_t = sim_t
        self._last_vlm_interval_s = round(interval_s, 2)
        if kind == "fast":
            self._vlm_update_count += 1
            if latency_ms is not None:
                self._last_vlm_ttft_ms = round(latency_ms, 1)
                self._goal_ttfts_ms.append(float(latency_ms))
            tag = f"#{self._vlm_update_count}"
            lat_str = f"TTFT {latency_ms:.0f}ms" if latency_ms is not None else "TTFT --"
        else:
            tag = label or "#R"
            lat_str = f"耗时 {latency_ms:.0f}ms" if latency_ms is not None else "耗时 --"
        line = f"{tag:<3} t={sim_t:5.2f}s (间隔 +{interval_s:4.2f}s | {lat_str})  输出: {actions_text}"
        entry = {
            "index": self._vlm_update_count,
            "kind": kind,
            "sim_t": round(sim_t, 2),
            "interval_s": round(interval_s, 2),
            "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
            "actions": actions_text,
            "line": line,
        }
        self._vlm_updates.append(entry)
        self._sync_hud()
        return entry

    # ------------------------------------------------------------------ Events
    def subscribe(self) -> asyncio.Queue[RuaEvent]:
        q: asyncio.Queue[RuaEvent] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[RuaEvent]) -> None:
        self._subscribers.discard(q)

    def on_event(self, cb: Callable[[RuaEvent], Awaitable[None] | None]) -> None:
        self._callbacks.append(cb)

    async def _emit(self, kind: str, **data: Any) -> None:
        if self.planner and kind in ("action.emit", "action.result"):
            self._planning.record_action(kind, data)
        ev = RuaEvent(kind=kind, data=data)
        self.history.log_event(ev)
        ev_dict = ev.to_dict()
        self._recent_events.append(ev_dict)
        if len(self._recent_events) > 120:
            self._recent_events = self._recent_events[-120:]
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(ev)
        for cb in list(self._callbacks):
            res = cb(ev)
            if asyncio.iscoroutine(res):
                await res

    def _reset_realtime_metrics(self) -> None:
        self._goal_start_wall = time.perf_counter()
        self._execution_start_wall = None
        self._execution_latency_ms = None
        self._goal_start_sim_t = self._sim_time_s()
        self._first_action_latency_ms = None
        self._grasp_sim_t = None
        self._complete_sim_t = None
        self._target_missed = False
        self._goal_rtfs.clear()
        self._goal_ttfts_ms.clear()

    def _mark_first_physical_action(self) -> None:
        if self._first_action_latency_ms is None and self._goal_start_wall is not None:
            self._first_action_latency_ms = round((time.perf_counter() - self._goal_start_wall) * 1000.0, 1)
            if self._execution_start_wall is not None:
                self._execution_latency_ms = round(
                    (time.perf_counter() - self._execution_start_wall) * 1000, 1
                )

    def _update_realtime_metrics(self, goal: str) -> dict[str, Any]:
        proprio = self.sim.get_proprioception()
        rtf = proprio.get("timing", {}).get("realtime_factor")
        if rtf is not None:
            self._goal_rtfs.append(float(rtf))
        bench = self.sim.get_benchmark_eval(goal)
        ge = bench.get("goal_eval") or {}
        metrics = ge.get("metrics") or {}
        sim_t = self._sim_time_s()
        if self._grasp_sim_t is None and (metrics.get("held") or bench.get("held_cube")):
            target = metrics.get("target_color")
            if target is None or bench.get("held_cube") == target or metrics.get("held"):
                self._grasp_sim_t = sim_t
        if metrics.get("missed"):
            self._target_missed = True
        if self._complete_sim_t is None and ge.get("completed"):
            self._complete_sim_t = sim_t
        return bench

    def get_realtime_metrics(self) -> dict[str, Any]:
        conv_fn = getattr(self.sim, "get_conveyor_state", None)
        conv = conv_fn() if callable(conv_fn) else None
        t0 = self._goal_start_sim_t
        time_to_grasp = (
            round(max(0.0, self._grasp_sim_t - t0), 2)
            if (self._grasp_sim_t is not None and t0 is not None)
            else None
        )
        time_to_complete = (
            round(max(0.0, self._complete_sim_t - t0), 2)
            if (self._complete_sim_t is not None and t0 is not None)
            else None
        )
        avg_ttft = (
            round(sum(self._goal_ttfts_ms) / len(self._goal_ttfts_ms), 1) if self._goal_ttfts_ms else None
        )
        avg_rtf = round(sum(self._goal_rtfs) / len(self._goal_rtfs), 3) if self._goal_rtfs else None
        return {
            "belt_speed_mps": conv.get("speed_mps") if isinstance(conv, dict) else None,
            "belt_running": conv.get("running") if isinstance(conv, dict) else None,
            "first_action_latency_ms": self._first_action_latency_ms,
            "execution_first_action_ms": self._execution_latency_ms,
            "time_to_grasp_s": time_to_grasp,
            "time_to_complete_s": time_to_complete,
            "target_missed": self._target_missed,
            "vlm_update_count": self._vlm_update_count,
            "avg_vlm_ttft_ms": avg_ttft,
            "avg_realtime_factor": avg_rtf,
        }

    # ------------------------------------------------------------------ State
    def status(self) -> dict[str, Any]:
        proprio = self.sim.get_proprioception()
        goal = self._current_goal or ""
        bench = self.sim.get_benchmark_eval(goal) if goal else {"held_cube": None, "goal_eval": None}
        conv_fn = getattr(self.sim, "get_conveyor_state", None)
        conveyor = conv_fn() if callable(conv_fn) else None
        presets = CONVEYOR_PRESET_COMMANDS if self.cfg.scene == "conveyor" else DEFAULT_PRESET_COMMANDS
        return {
            "state": self._state,
            "scene": self.cfg.scene,
            "model": self.llm.model,
            "control_mode": self.cfg.control_mode,
            "spatial_mode": getattr(self.sim, "spatial_mode", "rgb"),
            "planner": self._planning.status(self.planner),
            "understanding": {
                **self._initial.status(),
                "requested_mode": self.cfg.understanding_mode,
                "model": getattr(self.understanding, "model", None),
            },
            "usage": {
                key: dict(client.total_usage) if getattr(client, "total_usage", None) is not None else None
                for key, client in (
                    ("fast", self.llm),
                    ("planner", self.planner),
                    ("understanding", self.understanding),
                )
            },
            "perception_mode": "vision_only_real_world",
            "goal_epoch": self._goal_epoch,
            "current_goal": self._current_goal,
            "last_say": self._last_say,
            "goals_started": self._goals_started,
            "preemptions": self._preemptions,
            "last_preempt_ms": round(self._last_preempt_ms, 1) if self._last_preempt_ms is not None else None,
            "last_reflection": self._last_reflection.to_dict() if self._last_reflection else None,
            "proprioception": proprio,
            "conveyor": conveyor,
            "realtime_metrics": self.get_realtime_metrics(),
            "benchmark": bench,
            "vlm_updates": list(self._vlm_updates),
            "switch_info": dict(self._switch_info) if self._switch_info else None,
            "presets": list(presets),
            "session": self.history.summary(),
            "recent_events": self._recent_events[-30:],
        }

    async def control_conveyor(
        self, *, running: bool | None = None, speed: float | None = None
    ) -> dict[str, Any]:
        if self._initial.replay and self._initial.execution_sim_t is None and self._state == "running":
            raise ValueError("Stop the observation pass before changing the belt")
        ctrl_fn = getattr(self.sim, "submit_conveyor_control", None)
        if not callable(ctrl_fn):
            return {"supported": False}
        res = await asyncio.wrap_future(ctrl_fn(running=running, speed=speed))
        await self._emit("conveyor.updated", **res)
        return res

    # ------------------------------------------------------------------ Lifecycle & Preemption
    async def start(self) -> None:
        await asyncio.gather(
            *(client.start() for client in (self.llm, self.planner, self.understanding) if client is not None)
        )
        self.sim.set_hud("DuplexRUA (1:1 Realtime · Vision-Only)", "IDLE", completed=False)
        self._sync_hud(phase="待机", phase_color="idle", current_action="等待指令")
        await self._emit("runtime.ready", model=self.llm.model, session_id=self.history.session_id)

    async def aclose(self) -> None:
        """Stop motion before tearing down model transports."""
        await self.stop_current(reason="shutdown")
        for task in self._background_tasks:
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        await asyncio.gather(
            *(
                client.aclose()
                for client in (self.llm, self.planner, self.understanding)
                if client is not None
            )
        )

    def _cancel_background_scenario(self) -> None:
        # A manual command can arrive even before a scheduled scenario starts.
        # The scenario's own two calls to switch_command must not cancel it.
        task = self._scenario_task
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    async def stop_current(self, reason: str = "user_stop") -> float:
        """Immediately preempt any active LLM turn and physical robot motion."""
        async with self._lifecycle_lock:
            return await self._stop_current(reason)

    async def _stop_current(self, reason: str) -> float:
        t0 = time.perf_counter()
        self._cancel_background_scenario()
        self._cancel_event.set()
        self.sim.preempt_motion(reason=reason)
        task = self._active_task
        if task is not None and not task.done():
            self._state = "stopping"
            task.cancel()
            await asyncio.gather(task, self.llm.interrupt_active_turn(), return_exceptions=True)
        else:
            await self.llm.interrupt_active_turn()
        self._active_task = None
        self._planning = PlanningMemory(self._goal_epoch, self.cfg.planner_max_age_s)
        self._initial = UnderstandingState(
            self._goal_epoch, self.understanding is not None, replay=self.cfg.understanding_mode == "replay"
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._last_preempt_ms = elapsed_ms
        if reason != "superseded_by_new_command":
            self._current_goal = None
            self._state = "idle"
            self.sim.set_hud("DuplexRUA (1:1 Realtime)", "STOPPED", completed=False)
            await self._emit("goal.stopped", reason=reason, preempt_ms=round(elapsed_ms, 1))
        self._cancel_event.clear()
        return elapsed_ms

    async def switch_command(
        self,
        command: str,
        *,
        source: str = "preset",
        wait: bool = False,
    ) -> dict[str, Any]:
        """Accept a new command, instantly preempting any in-flight goal and arm motion."""
        goal = command.strip()
        if not goal:
            raise ValueError("Command must be non-empty")

        # Only registration is serialized. Waiting for the belt, inference or execution
        # must never prevent a subsequent stop or replacement from reaching the arm.
        async with self._lifecycle_lock:
            receipt = await self._register_goal(goal, source)
            task = self._active_task
        if not wait:
            return receipt
        assert task is not None
        try:
            return await task
        except asyncio.CancelledError:
            # A stop can cancel the registered task before it ever enters _drive_goal.
            if task.cancelled() and (self._cancel_event.is_set() or task is not self._active_task):
                return {"epoch": receipt["epoch"], "goal": goal, "status": "preempted", "steps": 0}
            self._preempt_cancelled_goal(receipt["epoch"])
            raise

    def _preempt_cancelled_goal(self, epoch: int) -> None:
        # Cancelling a caller awaiting switch_command bypasses stop_current.
        # A stop, planner interruption or replacement already owns its own cleanup.
        if epoch != self._goal_epoch or not self._can_plan(self._planning):
            return
        observing = self._initial.replay and self._initial.execution_sim_t is None
        if observing:
            self._initial.state = "cancelled"
        self.sim.preempt_motion(reason="replay_cancelled" if observing else "task_cancelled")
        self._state = "idle"

    def _use_observation_pass(self) -> bool:
        """Choose how to collect images, independently of what moves in those images."""
        if self.cfg.understanding_mode != "auto":
            return self.cfg.understanding_mode == "replay"
        if self.cfg.understanding_timeout_s is not None or not callable(self._submit_observation_pass):
            return False
        # Rewinding requires explicit opt-in by the simulator. Never infer support
        # from a scene label, a user instruction or an object's measured position.
        available = getattr(self.sim, "can_replay_observation", None)
        return callable(available) and available()

    async def _register_goal(self, goal: str, source: str) -> dict[str, Any]:
        self._cancel_background_scenario()
        prev_goal = self._current_goal
        preempted = self._active_task is not None and not self._active_task.done()
        preempt_ms: float | None = None
        if preempted:
            self._preemptions += 1
            preempt_ms = await self._stop_current(reason="superseded_by_new_command")
            sw_sim_t = self._sim_time_s()
            reason_cn = (
                "抓红前转向"
                if "on_approach" in source
                else ("抓取中打断" if "on_grasp" in source else "中途切换")
            )
            self._switch_info = {
                "sim_t": round(sw_sim_t, 2),
                "preempt_ms": round(preempt_ms, 1),
                "prev_goal": prev_goal or "",
                "new_goal": goal,
                "reason": reason_cn,
            }
            self._vlm_updates.append(
                {
                    "index": self._vlm_update_count,
                    "kind": "switch",
                    "sim_t": round(sw_sim_t, 2),
                    "interval_s": 0.0,
                    "latency_ms": round(preempt_ms, 1),
                    "actions": f"{prev_goal} -> {goal}",
                    "line": (
                        f"[切换] t={sw_sim_t:5.2f}s  指令切换 (抢占 {preempt_ms:.1f}ms · {reason_cn}): "
                        f"{prev_goal} ==> {goal}"
                    ),
                }
            )
            await self._emit(
                "goal.preempted",
                previous_goal=prev_goal,
                new_goal=goal,
                source=source,
                preempt_ms=round(preempt_ms, 1),
                sim_t=round(sw_sim_t, 2),
            )

        self._goal_epoch += 1
        epoch = self._goal_epoch
        self._planning = PlanningMemory(epoch, self.cfg.planner_max_age_s)
        observe = self.understanding is not None and not is_home_command(goal)
        self._initial = UnderstandingState(epoch, observe, replay=observe and self._use_observation_pass())
        self._goals_started += 1
        self._cancel_event.clear()
        self._current_goal = goal
        self._state = "running"
        self._last_reflection = None
        self._reset_realtime_metrics()
        self.history.log_goal(
            goal, epoch=epoch, source=source, preempted_goal=prev_goal if preempted else None
        )
        hud_goal = goal if goal.isascii() else f"RUA Goal #{epoch}"
        self.sim.set_hud(
            f"DuplexRUA | {hud_goal}", "PREEMPTED->RUN" if preempted else "RUNNING", completed=False
        )
        self._sync_hud(
            phase="指令切换 · 重新规划" if preempted else "阶段 1 · 初始规划",
            phase_color="orange" if preempted else "blue",
            current_action="VLM 推理中...",
        )
        await self._emit(
            "goal.started",
            epoch=epoch,
            goal=goal,
            source=source,
            preempted=preempted,
            preempt_ms=round(preempt_ms, 1) if preempt_ms is not None else None,
        )

        self._active_task = asyncio.create_task(
            self._drive_goal(goal, epoch=epoch, preempted=preempted), name=f"rua-goal-{epoch}"
        )
        return {
            "status": "started",
            "epoch": epoch,
            "goal": goal,
            "preempted": preempted,
            "preempt_ms": round(preempt_ms, 1) if preempt_ms is not None else None,
        }

    async def reset_scene(
        self,
        *,
        seed: int | None = None,
        randomize_cubes: bool = True,
        belt_speed: float | None = None,
        belt_running: bool | None = None,
    ) -> dict[str, Any]:
        """Stop the active goal and ensure model sessions will start with clean context."""
        async with self._lifecycle_lock:
            return await self._reset_scene(seed, randomize_cubes, belt_speed, belt_running)

    async def _reset_scene(
        self, seed: int | None, randomize_cubes: bool, belt_speed: float | None, belt_running: bool | None
    ) -> dict[str, Any]:
        if self._scenario_task is not None and not self._scenario_task.done():
            self._scenario_task.cancel()
            await asyncio.gather(self._scenario_task, return_exceptions=True)
            self._scenario_task = None
        await self._stop_current(reason="scene_reset")
        self._last_say = ""
        self._vlm_updates.clear()
        self._vlm_update_count = 0
        self._last_vlm_sim_t = None
        self._last_vlm_interval_s = None
        self._last_vlm_ttft_ms = None
        self._switch_info = None
        reset_kw: dict[str, Any] = {"seed": seed, "randomize_cubes": randomize_cubes}
        if belt_speed is not None:
            reset_kw["belt_speed"] = belt_speed
        if belt_running is not None:
            reset_kw["belt_running"] = belt_running
        fut = self.sim.submit_reset(**reset_kw)
        await asyncio.wrap_future(fut)
        if self._fast_reset_task is None or self._fast_reset_task.done():
            await self._reset_controller(self.cfg.understanding_timeout_s if self.understanding else None)
        # A cancelled provider may still be unwinding. In that case the next worker
        # will reset its own context under its lock before using any observations.
        if self.understanding is not None and not self._understanding_lock.locked():
            async with self._understanding_lock:
                await self.understanding.reset_thread()
                self._understanding_needs_reset = False
        if self.planner is not None and not self._planner_lock.locked():
            async with self._planner_lock:
                await self.planner.reset_thread()
                self._planner_needs_reset = False
        self.sim.set_hud("DuplexRUA (1:1 Realtime)", "IDLE", completed=False)
        self._sync_hud(phase="待机", phase_color="idle", current_action="场景已重置")
        await self._emit("scene.reset", seed=seed, randomize_cubes=randomize_cubes)
        return self.status()

    async def run_conveyor_demo(
        self,
        *,
        target_color: str = "green",
        goal: str | None = None,
    ) -> dict[str, Any]:
        """Run one automated conveyor-belt real-time grasping trial and return latency/success metrics."""
        zh_color = {"red": "红色", "green": "绿色", "blue": "蓝色"}.get(target_color.lower(), target_color)
        goal_text = goal or f"把传送带上的{zh_color}物块抓取并放到放置区"
        await self._emit("scenario.started", scene="conveyor", target_color=target_color, goal=goal_text)
        res = await self.switch_command(goal_text, source="conveyor_demo", wait=True)
        bench_final = self._update_realtime_metrics(goal_text)
        report = {
            "scene": "conveyor",
            "target_color": target_color,
            "goal": goal_text,
            "control_mode": self.cfg.control_mode,
            "result": res,
            "realtime_metrics": self.get_realtime_metrics(),
            "benchmark": bench_final,
            "vlm_updates": list(self._vlm_updates),
        }
        await self._emit("scenario.completed", **report)
        return report

    # ------------------------------------------------------------------ Automated Switch Scenario
    def start_switch_scenario(
        self,
        *,
        initial_goal: str = "把红色放到绿色物块上",
        switched_goal: str = "把蓝色放到绿色物块上",
        trigger: str = "on_approach",  # "on_approach" | "on_grasp" | "delay"
        delay_s: float = 10.0,
        max_wait_s: float = 75.0,
    ) -> dict[str, Any]:
        """Launch a repeatable mid-execution command-switch experiment in the background."""
        self._cancel_background_scenario()
        self._scenario_task = asyncio.create_task(
            self.run_switch_scenario(
                initial_goal=initial_goal,
                switched_goal=switched_goal,
                trigger=trigger,
                delay_s=delay_s,
                max_wait_s=max_wait_s,
            ),
            name="rua-switch-scenario",
        )
        return {
            "started": True,
            "initial_goal": initial_goal,
            "switched_goal": switched_goal,
            "trigger": trigger,
            "delay_s": delay_s,
        }

    async def run_switch_scenario(
        self,
        *,
        initial_goal: str = "把红色放到绿色物块上",
        switched_goal: str = "把蓝色放到绿色物块上",
        trigger: str = "on_approach",
        delay_s: float = 10.0,
        max_wait_s: float = 75.0,
    ) -> dict[str, Any]:
        """Run ``initial_goal``, preempt mid-execution to ``switched_goal``, and await completion."""
        await self._emit(
            "scenario.started",
            initial_goal=initial_goal,
            switched_goal=switched_goal,
            trigger=trigger,
            delay_s=delay_s,
        )
        await self.switch_command(initial_goal, source="scenario_initial", wait=False)
        initial_task = self._active_task

        def still_current() -> bool:
            # --auto-demo also runs this coroutine directly, outside _scenario_task.
            return initial_task is self._active_task and not self._cancel_event.is_set()

        # The scenario timer bounds the wait for an execution event. It must
        # never replace a goal while the observer is still reviewing its first pass.
        assert initial_task is not None
        initial = self._initial
        while still_current() and initial.enabled and initial.wait_ms is None and not initial_task.done():
            await asyncio.sleep(0.05)
        if still_current() and initial.failure:
            return {
                "initial_goal": initial_goal,
                "switched_goal": switched_goal,
                "switch_trigger": "observation_failed",
                "result": await initial_task,
            }

        t0 = time.monotonic()
        switched_reason = "timeout"
        first_motion_at: float | None = None
        init_tcp = self.sim.get_proprioception().get("eef_pose", {}).get("position", [0, 0, 0])

        while time.monotonic() - t0 < max_wait_s:
            await asyncio.sleep(0.05)
            if not still_current():
                break
            proprio = self.sim.get_proprioception()
            tcp = proprio.get("eef_pose", {}).get("position", init_tcp)
            gap_m = float(proprio.get("gripper", {}).get("gap_m", 0.085))
            moved = sum((a - b) ** 2 for a, b in zip(tcp, init_tcp, strict=True)) ** 0.5
            if moved > 0.025 and first_motion_at is None:
                first_motion_at = time.monotonic()

            if trigger == "on_approach":
                bench = self.sim.get_benchmark_eval(initial_goal)
                approach_dist = 0.11 if self.cfg.control_mode == "delta" else 0.13
                if (
                    bench.get("held_cube") is None
                    and gap_m > 0.065
                    and (moved >= approach_dist or tcp[2] < 0.145)
                ):
                    switched_reason = f"on_approach(moved={moved:.2f}m,z={tcp[2]:.2f}m)"
                    break
            elif trigger == "on_grasp":
                bench = self.sim.get_benchmark_eval(initial_goal)
                if bench.get("held_cube") is not None:
                    # Wait 0.4s so the cube is visibly lifted mid-air before preempting!
                    await asyncio.sleep(0.4)
                    switched_reason = f"on_grasp({bench['held_cube']})"
                    break
            elif trigger == "delay" and first_motion_at is not None:
                if time.monotonic() - first_motion_at >= delay_s:
                    switched_reason = f"delay({delay_s:.1f}s)"
                    break

            if self._active_task is not None and self._active_task.done():
                switched_reason = "initial_finished_early"
                break

        if still_current():
            await self._emit("scenario.switching", reason=switched_reason, switched_goal=switched_goal)
        # A stop or manual takeover may occur during the grasp delay or an event callback.
        if not still_current():
            if initial_task is self._active_task and self._planning.stop_reason:
                return {
                    "initial_goal": initial_goal,
                    "switched_goal": switched_goal,
                    "switch_trigger": "planner_stopped",
                    "result": await initial_task,
                }
            return {
                "initial_goal": initial_goal,
                "switched_goal": switched_goal,
                "switch_trigger": "preempted",
                "result": {"status": "preempted"},
            }
        res = await self.switch_command(switched_goal, source=f"scenario_switch:{switched_reason}", wait=True)
        bench_final = self.sim.get_benchmark_eval(switched_goal)
        report = {
            "initial_goal": initial_goal,
            "switched_goal": switched_goal,
            "switch_trigger": switched_reason,
            "switch_info": dict(self._switch_info) if self._switch_info else None,
            "preempt_ms": self._last_preempt_ms,
            "vlm_updates": list(self._vlm_updates),
            "result": res,
            "benchmark": bench_final,
        }
        await self._emit("scenario.completed", **report)
        return report

    async def _reset_controller(self, timeout: float | None = None) -> None:
        """Never issue new actions on a thread that may still contain an old task summary."""
        self._fast_needs_reset = True
        task = self._fast_reset_task
        if task is None or task.done():
            task = asyncio.create_task(self.llm.reset_thread(), name="rua-reset-controller")
            self._fast_reset_task = task
            self._track_worker(task)
            # Observe errors even when all callers have timed out or been preempted.
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        # A slow reset may outlive this goal. A replacement must join the same reset.
        done, _ = await asyncio.wait([task], timeout=timeout)
        if not done:
            raise asyncio.TimeoutError("Controller reset exceeded the initial wait budget")
        task.result()
        self._fast_needs_reset = False

    # ------------------------------------------------------------------ Parallel visual planning
    async def _drive_goal(self, goal: str, *, epoch: int, preempted: bool) -> dict[str, Any]:
        if self.cfg.scene == "conveyor" and not self._initial.replay and not is_home_command(goal):
            ctrl_fn = getattr(self.sim, "submit_conveyor_control", None)
            if callable(ctrl_fn):
                try:
                    await asyncio.wrap_future(ctrl_fn(running=True))
                except asyncio.CancelledError:
                    self._preempt_cancelled_goal(epoch)
                    return {"epoch": epoch, "goal": goal, "status": "preempted", "steps": 0}
                except Exception as exc:
                    self._state = "idle"
                    await self._emit("error", epoch=epoch, message=type(exc).__name__)
                    return {"epoch": epoch, "goal": goal, "status": "error", "steps": 0}

        run = self._run_goal_delta if self.cfg.control_mode == "delta" else self._run_goal
        memory, initial = self._planning, self._initial
        analyzer = planner = None
        try:
            if initial.replay:
                analyzer = asyncio.create_task(
                    self._observe_then_replay(goal, memory, initial), name=f"rua-replay-{epoch}"
                )
                self._track_worker(analyzer)
                # No thinking deadline. Keep cancellation independent of the provider's cleanup.
                await asyncio.wait([analyzer])
                analyzer.result()
                if initial.state != "ready" or initial.execution_sim_t is None:
                    return {
                        "epoch": epoch,
                        "goal": goal,
                        "status": "error",
                        "error": initial.failure or "replay_failed",
                        "steps": 0,
                    }
            elif self.understanding is not None or self.cfg.understanding_control_wait_s:
                started = time.monotonic()
                deadline = self.cfg.understanding_timeout_s
                control_wait = self.cfg.understanding_control_wait_s
                # A return-home request bypasses observation but still resets history.
                if initial.enabled or control_wait:
                    initial.state = "observing" if initial.enabled else "control"
                    self._sync_hud(
                        phase="任务理解" if initial.enabled else "对照等待",
                        phase_color="blue",
                        current_action="观察任务场景" if initial.enabled else "等待开始",
                    )
                    await self._emit(
                        "understanding.started",
                        epoch=epoch,
                        control=not initial.enabled,
                        mode="brief" if initial.enabled else "control",
                    )
                if initial.enabled:
                    analyzer = asyncio.create_task(
                        self._understand(goal, memory, initial, started), name=f"rua-understand-{epoch}"
                    )
                    self._track_worker(analyzer)
                # The fast session may contain a previous goal's one-shot summary.
                if self._fast_needs_reset:
                    try:
                        await self._reset_controller(
                            None if deadline is None else max(0, started + deadline - time.monotonic())
                        )
                    except Exception as exc:
                        self.sim.preempt_motion(reason="controller_reset_failed")
                        self._state = "idle"
                        initial.state = "error"
                        self._sync_hud(phase="会话重置失败", phase_color="orange", current_action="已停止")
                        await self._emit(
                            "error", epoch=epoch, message=f"Controller reset failed ({type(exc).__name__})"
                        )
                        return {
                            "epoch": epoch,
                            "goal": goal,
                            "status": "error",
                            "error": "controller_reset_failed",
                            "steps": 0,
                        }
                if analyzer is not None:
                    budget = None if deadline is None else max(0, started + deadline - time.monotonic())
                    done, _ = await asyncio.wait([analyzer], timeout=budget)
                    reason = initial.state if done else "timeout"
                    if not done and initial.state == "observing":
                        # Do not complete a clip with images from an arm that is already moving.
                        analyzer.cancel()
                        initial.state = "expired"
                        await self._emit("understanding.expired", epoch=epoch)
                elif control_wait:
                    await asyncio.sleep(max(0, control_wait - (time.monotonic() - started)))
                    reason = "control"
                if initial.enabled or control_wait:
                    initial.wait_ms = round((time.monotonic() - started) * 1000, 1)
                    await self._emit(
                        "understanding.released", epoch=epoch, wait_ms=initial.wait_ms, reason=reason
                    )
                    self._sync_hud(phase="快速推理", phase_color="purple", current_action="等待最新画面")
            if not self._can_plan(memory):
                return {"epoch": epoch, "goal": goal, "status": "preempted", "steps": 0}
            if self.planner is not None:
                planner = asyncio.create_task(self._plan_loop(goal, memory), name=f"rua-planner-{epoch}")
                self._track_worker(planner)
            self._fast_needs_reset = self.understanding is not None
            result = await run(goal, epoch=epoch, preempted=preempted)
            if result["status"] == "preempted":
                self._preempt_cancelled_goal(epoch)
        except asyncio.CancelledError:
            self._preempt_cancelled_goal(epoch)
            result = {"epoch": epoch, "goal": goal, "status": "preempted", "steps": 0}
        finally:
            pending = [task for task in (analyzer, planner) if task and not task.done()]
            for task in pending:
                if task is not planner or not memory.stop_reason:
                    task.cancel()
            if pending:
                # Providers can be slow to acknowledge cancellation. Per-client locks and
                # epoch checks prevent a late result from reaching a replacement goal.
                await asyncio.wait(pending, timeout=0.1)
            if initial.state in ("observing", "analyzing", "restoring"):
                initial.state = "cancelled"

        if memory.stop_reason and memory is self._planning:
            self._state = "idle"
            self.sim.set_hud("DuplexRUA", "PLANNER STOP", completed=False)
            self._sync_hud(phase="慢规划急停", phase_color="orange", current_action=memory.stop_reason)
            result.update(status="planner_stopped", reason=memory.stop_reason)
            await self._emit("goal.finished", **result)
        return result

    def _track_worker(self, worker: asyncio.Task[None]) -> None:
        self._background_tasks.add(worker)
        worker.add_done_callback(self._background_tasks.discard)

    async def _observe_then_replay(
        self, goal: str, memory: PlanningMemory, initial: UnderstandingState
    ) -> None:
        """Wait for a complete observation and a valid summary before ever starting pass two."""
        assert self.understanding is not None
        epoch = memory.epoch
        started = time.monotonic()
        submit = self._submit_observation_pass
        assert callable(submit)

        def check_active() -> None:
            if not self._can_plan(memory) or self._initial is not initial:
                raise asyncio.CancelledError

        async def change_pass(phase: str) -> dict[str, Any]:
            check_active()
            result = await asyncio.wrap_future(submit(phase))
            check_active()
            if not result.get("ok") or result.get("preempted"):
                raise RuntimeError("Simulator rejected replay phase")
            return result

        async def pause() -> None:
            await change_pass("pause")

        try:
            check_active()
            initial.state = "observing"
            self._sync_hud(phase="第一遍 · 全程观察", phase_color="blue", current_action="机械臂保持静止")
            await self._emit(
                "understanding.started",
                epoch=epoch,
                control=False,
                mode="replay",
                model=self.understanding.model,
            )
            first = await change_pass("observe")
            start, duration = float(first["sim_time_s"]), float(first["duration_s"])
            if not math.isfinite(start) or not math.isfinite(duration) or duration <= 0:
                raise ValueError("Invalid observation pass timing")
            initial.pass_started_s, initial.duration_s = start, duration
            await self._emit(
                "understanding.pass_started",
                epoch=epoch,
                pass_number=1,
                sim_time_s=start,
                duration_s=duration,
            )
            clip = await sample_pass(
                self.sim,
                self.history,
                self._format_observation,
                goal=goal,
                initial=initial,
                sim_time=self._sim_time_s,
                pause=pause,
            )
            check_active()
            initial.state = "analyzing"
            initial.captured_at = clip.captured_at
            self._sync_hud(phase="第一遍 · 总结任务", phase_color="purple", current_action="预演已暂停")
            await self._emit("understanding.sampled", epoch=epoch, samples=clip.samples, images=clip.paths)
            async with self._understanding_lock:
                check_active()
                if self._understanding_needs_reset:
                    await self.understanding.reset_thread()
                    check_active()
                self._understanding_needs_reset = True
                submitted = time.monotonic()
                context = await self.understanding.understand(clip.prompt, clip.paths)
                check_active()
                if not isinstance(context, TaskContext):
                    raise ValueError("Invalid task understanding result")
            now = time.monotonic()
            initial.context = context
            initial.elapsed_ms = round((now - started) * 1000, 1)
            initial.state = "restoring"
            await self._emit(
                "understanding.updated",
                epoch=epoch,
                late=False,
                samples=clip.samples,
                request_ms=round((now - submitted) * 1000, 1),
                elapsed_ms=initial.elapsed_ms,
                context=context.to_dict(),
            )
            check_active()
            if self._fast_needs_reset:
                await self._reset_controller()
            self._sync_hud(phase="第二遍 · 恢复起点", phase_color="blue", current_action="恢复初始布局")
            second = await change_pass("execute")
            restart = float(second["sim_time_s"])
            if not math.isfinite(restart) or restart < start + duration - 0.01:
                raise ValueError("Replay restarted before a complete pass")
            self._execution_start_wall = time.perf_counter()
            initial.execution_sim_t = self._goal_start_sim_t = restart
            initial.state = "ready"
            initial.wait_ms = round((time.monotonic() - started) * 1000, 1)
            await self._emit(
                "understanding.pass_started",
                epoch=epoch,
                pass_number=2,
                sim_time_s=initial.execution_sim_t,
                duration_s=duration,
            )
            await self._emit("understanding.released", epoch=epoch, wait_ms=initial.wait_ms, reason="ready")
            self._sync_hud(phase="第二遍 · 开始执行", phase_color="purple", current_action="读取新画面")
        except Exception as exc:
            check_active()
            # Never execute from the end of pass one, or after a failed analysis.
            self.sim.preempt_motion(reason="replay_failed")
            self._state = "idle"
            initial.failure = f"replay_{initial.state}_failed"
            initial.state = "error"
            self._sync_hud(phase="任务理解失败", phase_color="orange", current_action="已停止，请检查并复位")
            await self._emit(
                "understanding.error", epoch=epoch, error=type(exc).__name__, stage=initial.failure
            )
            await self._emit(
                "goal.finished", epoch=epoch, goal=goal, status="error", error=initial.failure, steps=0
            )

    async def _understand(
        self, goal: str, memory: PlanningMemory, initial: UnderstandingState, started: float
    ) -> None:
        """Publish at most one assessment, even when it finishes after fast control starts."""
        assert self.understanding is not None
        epoch = memory.epoch
        try:
            async with self._understanding_lock:
                if self._understanding_needs_reset:
                    await self.understanding.reset_thread()
                if not self._can_plan(memory):
                    return
                clip = await sample_clip(
                    self.sim,
                    self.history,
                    self._format_observation,
                    goal=goal,
                    epoch=epoch,
                    window_s=self.cfg.understanding_window_s,
                )
                if not self._can_plan(memory) or initial.state != "observing":
                    return
                initial.state = "analyzing"
                initial.samples_collected = len(clip.samples)
                captured = clip.captured_at
                initial.captured_at = captured
                self._understanding_needs_reset = True
                submitted = time.monotonic()
                bounded = self.cfg.understanding_timeout_s is not None
                context = await asyncio.wait_for(
                    self.understanding.understand(clip.prompt, clip.paths),
                    timeout=max(0, captured + CONTEXT_MAX_AGE_S - submitted) if bounded else None,
                )
                if not self._can_plan(memory):
                    return
                now = time.monotonic()
                initial.elapsed_ms = round((now - started) * 1000, 1)
                if bounded and now - captured >= CONTEXT_MAX_AGE_S:
                    initial.state = "expired"
                    await self._emit("understanding.expired", epoch=epoch)
                    return
                if not isinstance(context, TaskContext):
                    raise ValueError("Invalid task understanding result")
                initial.context = context
                late = initial.wait_ms is not None
                initial.state = "late" if late else "ready"
                await self._emit(
                    "understanding.updated",
                    epoch=epoch,
                    late=late,
                    samples=clip.samples,
                    request_ms=round((now - submitted) * 1000, 1),
                    elapsed_ms=initial.elapsed_ms,
                    context=context.to_dict(),
                )
        except Exception as exc:
            if self._can_plan(memory):
                initial.elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                initial.state = "expired" if isinstance(exc, asyncio.TimeoutError) else "error"
                await self._emit(f"understanding.{initial.state}", epoch=epoch, error=type(exc).__name__)

    async def _initial_guidance(self, consumer: Literal["fast", "planner"], turn: int) -> str:
        initial = self._initial
        text = initial.consume(consumer, control_mode=self.cfg.control_mode)
        if text:
            await self._emit(
                "understanding.used",
                epoch=initial.epoch,
                consumer=consumer,
                turn=turn,
                previous_pass=initial.replay,
                motion_fresh=initial.motion_fresh,
            )
        return text

    def _can_plan(self, memory: PlanningMemory) -> bool:
        return (
            memory is self._planning
            and memory.epoch == self._goal_epoch
            and self._state == "running"
            and not self._cancel_event.is_set()
        )

    async def _plan_loop(self, goal: str, memory: PlanningMemory) -> None:
        """Sample independently even while a long primitive or a fast stream is in flight."""
        assert self.planner is not None
        async with self._planner_lock:
            reset = self._planner_needs_reset
            request_id = 0
            last_seq = None
            next_request = 0.0
            while self._can_plan(memory):
                if next_request > time.monotonic():
                    await asyncio.sleep(next_request - time.monotonic())
                    if not self._can_plan(memory):
                        return
                request_id += 1
                common = {"epoch": memory.epoch, "request_id": request_id}
                next_request = time.monotonic() + self.cfg.planner_interval_s
                try:
                    if reset:
                        await self.planner.reset_thread()
                        reset = False
                    self._planner_needs_reset = True
                    frame, paths = await self._capture_and_archive(f"e{memory.epoch}_plan{request_id}")
                    if not self._can_plan(memory):
                        return
                    if frame is None or frame.seq == last_seq:
                        continue
                    last_seq = frame.seq
                    started = time.monotonic()
                    next_request = started + self.cfg.planner_interval_s
                    captured = started - max(0.0, time.time() - frame.wall_ts)
                    if started - captured >= memory.max_age_s:
                        await self._emit("planner.expired", **common, seq=frame.seq)
                        continue
                    observation = self._execution_observation(frame)
                    guidance = await self._initial_guidance("planner", request_id)
                    if guidance:
                        observation += "\n" + guidance
                    source = None
                    if self.cfg.control_mode == "delta":
                        source = ToolState.from_pose(self._observation_proprio(frame))
                        observation += "\n" + DELTA_PLANNER_HINT
                    prompt = memory.prompt(goal, observation)
                    memory.in_flight = True
                    await self._emit("planner.started", **common, seq=frame.seq)
                    try:
                        plan = await asyncio.wait_for(
                            self.planner.plan(prompt, paths), memory.max_age_s - (time.monotonic() - captured)
                        )
                    except asyncio.TimeoutError:
                        if time.monotonic() - captured < memory.max_age_s:
                            raise
                        await self._emit("planner.expired", **common, seq=frame.seq)
                        continue
                    if not self._can_plan(memory):
                        return
                    now = time.monotonic()
                    if now - captured >= memory.max_age_s:
                        await self._emit("planner.expired", **common, seq=frame.seq)
                        continue
                    memory.in_flight = False
                    memory.latest = PlanUpdate(plan, captured, request_id, source)
                    data = dict(
                        **common, seq=frame.seq, elapsed_ms=round((now - started) * 1000, 1), **plan.to_dict()
                    )
                    if plan.emergency_stop:
                        # No await between validation, invalidating queued actions and preempting motion.
                        self._cancel_event.set()
                        self._state = "stopping"
                        self.sim.preempt_motion(reason="planner_stopped")
                        assert self._active_task is not None
                        self._active_task.cancel()
                        await asyncio.gather(
                            self.llm.interrupt_active_turn(),
                            self._emit("planner.stopped", **data),
                            return_exceptions=True,
                        )
                        return
                    memory.updates += 1
                    await self._emit("planner.updated", **data)
                except Exception as exc:
                    if not self._can_plan(memory):
                        return
                    memory.errors += 1
                    await self._emit("planner.error", **common, error=type(exc).__name__)
                finally:
                    memory.in_flight = False

    async def _with_advice(self, feedback: str, step: int, *, tool: ToolState | None = None) -> str:
        memory = self._planning
        guidance = await self._initial_guidance("fast", step)
        if guidance:
            feedback = "\n".join(filter(None, (feedback, guidance)))
        advice = memory.delta_advice(tool) if tool is not None else memory.advice
        if not advice or memory.latest is None:
            return feedback
        age = memory.latest.age_s
        await self._emit(
            "planner.used",
            epoch=memory.epoch,
            request_id=memory.latest.request_id,
            step=step,
            age_s=round(age, 3),
        )
        return (
            f"{feedback}\nVisual advice from {age:.1f}s ago (optional, prefer current evidence): {advice}"
        ).strip()

    # ------------------------------------------------------------------ Internal execution helpers
    def _validate_execution_frame(self, bundle: RuaFrameBundle | None) -> None:
        """Keep images from the observation pass out of both action loops after a rewind."""
        restarted = self._initial.execution_sim_t
        if restarted is not None and (
            bundle is None
            or not math.isfinite(bundle.sim_time_s)
            or bundle.sim_time_s <= restarted
            or not bundle.d435_jpeg
            or not bundle.wrist_jpeg
        ):
            raise ValueError("No fresh execution-pass images")

    async def _capture_and_archive(self, label: str) -> tuple[RuaFrameBundle | None, list[str]]:
        bundle = await asyncio.to_thread(self.sim.request_fresh_frames, 0.8)
        if bundle is None:
            bundle = self.sim.get_latest_frames()
        self._validate_execution_frame(bundle)
        if bundle is None:
            return None, []
        saved = self.history.save_frame_bundle(bundle, label=label)
        paths = saved.image_paths
        return saved, paths

    def _observation_proprio(self, bundle: RuaFrameBundle | None) -> dict[str, Any]:
        # JPEG encoding and VLM inference run asynchronously with the physics loop.
        if bundle is not None and bundle.proprio is not None:
            return bundle.proprio
        return self.sim.get_proprioception()

    def _execution_observation(self, bundle: RuaFrameBundle | None) -> str:
        """Only execution views include a third image. Opening clips retain their RGB order."""
        observation = self._format_observation(bundle)
        if bundle is not None and bundle.spatial is not None:
            observation += "\n" + bundle.spatial.view_description
        return observation

    def _format_observation(self, bundle: RuaFrameBundle | None) -> str:
        """Expose the camera timestamp and measured state, without object or benchmark fields."""
        p = self._observation_proprio(bundle)
        eef = p.get("eef_pose", {})
        pos = eef.get("position", [0.45, 0.00, 0.25])
        yaw = eef.get("yaw_deg", 0.0)
        rpy = eef.get("rpy_deg", [0.0, 0.0, yaw])
        grip = p.get("gripper", {})
        timing = p.get("timing", {})
        gap_mm = grip.get("gap_mm", 85.0)
        grip_cmd = grip.get("command", -1.0)
        frame = f"RGB pair #{bundle.seq} captured at {bundle.ts_str}" if bundle else "No images available"
        restart = self._initial.execution_sim_t
        if restart is not None and bundle is not None:
            frame += (
                f" | elapsed since pass two started: {bundle.sim_time_s - restart:.2f} simulation seconds"
            )
        return (
            f"{frame}\n"
            f"- EEF 6D Pose: pos=({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}) m, "
            f"rpy_deg=(roll={rpy[0]:+.1f}, pitch={rpy[1]:+.1f}, yaw={rpy[2]:+.1f})\n"
            f"- Robotiq Gripper: gap={gap_mm:.1f} mm (cmd={grip_cmd:.2f})\n"
            f"- Real-time clock: sim_t={timing.get('sim_time_s', 0.0):.2f}s "
            f"(rtf={timing.get('realtime_factor', 1.0):.2f}x)"
        )

    async def _execute_command(self, cmd: RuaCommand, *, epoch: int) -> RuaActionResult:
        t0 = time.perf_counter()
        if self._cancel_event.is_set() or epoch != self._goal_epoch:
            return RuaActionResult(command=cmd, ok=True, preempted=True)

        verb = cmd.verb
        a = cmd.args
        try:
            if verb == "say":
                self._last_say = str(a.get("text", "")).strip()
                await self._emit("assistant.say", epoch=epoch, text=self._last_say)
                return RuaActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

            if verb in ("done", "escalate", "noop"):
                return RuaActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

            if verb == "wait":
                ms = int(a.get("ms", 400))
                try:
                    await asyncio.wait_for(self._cancel_event.wait(), timeout=ms / 1000.0)
                    return RuaActionResult(
                        command=cmd, ok=True, preempted=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0
                    )
                except asyncio.TimeoutError:
                    return RuaActionResult(
                        command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0
                    )

            async def _run_sub(fut_obj) -> dict[str, Any]:
                return await asyncio.wrap_future(fut_obj)

            if verb in ("pick_pixel", "place_pixel", "drop_pixel"):
                self._mark_first_physical_action()
                u, v = a["u"], a["v"]
                default_plane_z = (
                    0.0
                    if verb == "drop_pixel"
                    else (0.081 if (verb == "pick_pixel" and self.cfg.scene == "conveyor") else 0.045)
                )
                plane_z = a.get("plane_z", default_plane_z)
                yaw_deg = a.get("yaw_deg")
                total_steps = 0
                last_res: dict[str, Any] = {"ok": True, "preempted": False}
                if verb == "pick_pixel":
                    on_belt_pick = plane_z >= 0.070 or self.cfg.scene == "conveyor"
                    hover_z = 0.185 if on_belt_pick else 0.145
                    grasp_z = float(a.get("z", 0.069 if on_belt_pick else 0.033))
                    tag_prefix = "转向抓取" if self._preemptions > 0 else "趋近抓取"
                    sub_ops = [
                        (
                            f"{tag_prefix} · 悬停上方",
                            "cyan" if self._preemptions > 0 else "blue",
                            f"{cmd.raw} [1/4 悬停上方]",
                            lambda: self.sim.submit_goto_pixel(
                                u, v, hover_z, plane_z=plane_z, yaw_deg=yaw_deg, gripper=-1.0
                            ),
                        ),
                        (
                            f"{tag_prefix} · 下降对准",
                            "cyan" if self._preemptions > 0 else "blue",
                            f"{cmd.raw} [2/4 下降对准]",
                            lambda: self.sim.submit_goto_pixel(
                                u, v, grasp_z, plane_z=plane_z, yaw_deg=yaw_deg
                            ),
                        ),
                        (
                            f"{tag_prefix} · 闭合抓取",
                            "cyan" if self._preemptions > 0 else "blue",
                            f"{cmd.raw} [3/4 闭合夹爪]",
                            lambda: self.sim.submit_gripper(0.12, steps=14 if on_belt_pick else 16),
                        ),
                        (
                            f"{tag_prefix} · 抬升物块",
                            "cyan" if self._preemptions > 0 else "blue",
                            f"{cmd.raw} [4/4 抬升]",
                            lambda: self.sim.submit_move_delta(0.0, 0.0, 0.115),
                        ),
                    ]
                elif verb == "place_pixel":
                    is_stack2 = plane_z >= 0.080
                    place_z = float(a.get("z", 0.125 if is_stack2 else 0.080))
                    hover_z = max(0.195 if is_stack2 else 0.145, place_z + 0.065)
                    sub_ops = [
                        (
                            "叠放目标 · 移至上方",
                            "amber",
                            f"{cmd.raw} [1/4 移至基座上方]",
                            lambda: self.sim.submit_goto_pixel(
                                u, v, hover_z, plane_z=plane_z, yaw_deg=yaw_deg
                            ),
                        ),
                        (
                            "叠放目标 · 下降对齐",
                            "amber",
                            f"{cmd.raw} [2/4 下降对齐]",
                            lambda: self.sim.submit_goto_pixel(
                                u, v, place_z, plane_z=plane_z, yaw_deg=yaw_deg
                            ),
                        ),
                        (
                            "叠放目标 · 松开释放",
                            "amber",
                            f"{cmd.raw} [3/4 松开夹爪]",
                            lambda: self.sim.submit_gripper(-1.0, steps=14),
                        ),
                        (
                            "叠放目标 · 抬升撤离",
                            "amber",
                            f"{cmd.raw} [4/4 抬升撤离]",
                            lambda: self.sim.submit_move_delta(0.0, 0.0, 0.095),
                        ),
                    ]
                else:  # drop_pixel
                    curr_z = (
                        self.sim.get_proprioception().get("eef_pose", {}).get("position", [0, 0, 0.15])[2]
                    )
                    sub_ops = []
                    if curr_z < 0.12:
                        sub_ops.append(
                            (
                                "安全放回旧物块 · 抬升",
                                "orange",
                                f"{cmd.raw} [抬升]",
                                lambda: self.sim.submit_move_delta(0.0, 0.0, 0.145 - curr_z),
                            )
                        )
                    sub_ops.extend(
                        [
                            (
                                "安全放回旧物块 · 移至空位",
                                "orange",
                                f"{cmd.raw} [移至空位]",
                                lambda: self.sim.submit_goto_pixel(
                                    u, v, 0.145, plane_z=plane_z, yaw_deg=yaw_deg
                                ),
                            ),
                            (
                                "安全放回旧物块 · 轻放",
                                "orange",
                                f"{cmd.raw} [下降轻放]",
                                lambda: self.sim.submit_goto_pixel(
                                    u, v, float(a.get("z", 0.036)), plane_z=plane_z, yaw_deg=yaw_deg
                                ),
                            ),
                            (
                                "安全放回旧物块 · 松开",
                                "orange",
                                f"{cmd.raw} [松开夹爪]",
                                lambda: self.sim.submit_gripper(-1.0, steps=14),
                            ),
                            (
                                "安全放回旧物块 · 抬升",
                                "orange",
                                f"{cmd.raw} [抬升撤离]",
                                lambda: self.sim.submit_move_delta(0.0, 0.0, 0.115),
                            ),
                        ]
                    )
                for ph_label, ph_col, act_label, make_fut in sub_ops:
                    if self._cancel_event.is_set() or epoch != self._goal_epoch:
                        return RuaActionResult(
                            command=cmd,
                            ok=True,
                            preempted=True,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            steps_taken=total_steps,
                        )
                    self._sync_hud(phase=ph_label, phase_color=ph_col, current_action=act_label)
                    last_res = await _run_sub(make_fut())
                    total_steps += int(last_res.get("steps_taken", 0))
                    if last_res.get("preempted"):
                        return RuaActionResult(
                            command=cmd,
                            ok=True,
                            preempted=True,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            steps_taken=total_steps,
                            detail=dict(last_res),
                        )
                    if not last_res.get("ok", True) or last_res.get("reached") is False:
                        break  # A missed approach must not trigger descent, gripping or release.
                ok = bool(last_res.get("ok", True)) and last_res.get("reached") is not False
                return RuaActionResult(
                    command=cmd,
                    ok=ok,
                    error=None if ok else (last_res.get("error") or "motion_not_reached"),
                    preempted=False,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    steps_taken=total_steps,
                    detail=dict(last_res),
                )

            if verb in ("goto_pixel", "move", "move_delta", "grip", "home"):
                self._mark_first_physical_action()
                self._sync_hud(
                    phase="微调动作" if self._preemptions > 0 else "执行动作",
                    phase_color="cyan" if self._preemptions > 0 else "blue",
                    current_action=cmd.raw,
                )
            if verb == "goto_pixel":
                fut = self.sim.submit_goto_pixel(
                    u=a["u"],
                    v=a["v"],
                    z=a["z"],
                    plane_z=a.get("plane_z", 0.045),
                    yaw_deg=a.get("yaw_deg"),
                    gripper=a.get("gripper"),
                )
            elif verb == "move":
                fut = self.sim.submit_move_pose(
                    x=a["x"],
                    y=a["y"],
                    z=a["z"],
                    roll_deg=a.get("roll_deg"),
                    pitch_deg=a.get("pitch_deg"),
                    yaw_deg=a.get("yaw_deg"),
                    gripper=a.get("gripper"),
                )
            elif verb == "move_delta":
                fut = self.sim.submit_move_delta(
                    dx=a["dx"],
                    dy=a["dy"],
                    dz=a["dz"],
                    droll_deg=a.get("droll_deg", 0.0),
                    dpitch_deg=a.get("dpitch_deg", 0.0),
                    dyaw_deg=a.get("dyaw_deg", 0.0),
                    gripper=a.get("gripper"),
                )
            elif verb == "grip":
                grip_steps = (
                    12
                    if (self.cfg.scene == "conveyor" and "steps" not in cmd.raw.lower())
                    else a.get("steps", 16)
                )
                fut = self.sim.submit_gripper(a["command"], steps=grip_steps)
            elif verb == "home":
                fut = self.sim.submit_go_home()
            else:
                return RuaActionResult(command=cmd, ok=False, error=f"Unsupported verb: {verb}")

            res = await asyncio.wrap_future(fut)
            preempted = bool(res.get("preempted", False))
            ok = bool(res.get("ok", True)) and (preempted or res.get("reached") is not False)
            return RuaActionResult(
                command=cmd,
                ok=ok,
                preempted=preempted,
                error=res.get("error") or (None if ok else "motion_not_reached"),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                steps_taken=int(res.get("steps_taken", 0)),
                detail=dict(res),
            )
        except asyncio.CancelledError:
            self._preempt_cancelled_goal(epoch)
            raise
        except Exception as exc:
            return RuaActionResult(
                command=cmd,
                ok=False,
                error=str(exc),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    async def _execute_stream(
        self,
        cmd_queue: asyncio.Queue[RuaCommand | None],
        step_results: list[RuaActionResult],
        epoch: int,
        step: int,
    ) -> None:
        """Run one streamed batch in order. Discard subsequent commands after any failure."""
        while True:
            cmd = await cmd_queue.get()
            if cmd is None:
                return
            if self._cancel_event.is_set() or epoch != self._goal_epoch:
                continue
            await self._emit("action.emit", epoch=epoch, step=step, raw=cmd.raw, verb=cmd.verb, args=cmd.args)
            res = await self._execute_command(cmd, epoch=epoch)
            step_results.append(res)
            await self._emit("action.result", epoch=epoch, step=step, **res.to_dict())
            if res.preempted or not res.ok:
                return

    async def _invalid_action(self, *, epoch: int, step: int, attempts: int, executed: str = "") -> bool:
        """Record a rejected response and stop motion when the retry budget is exhausted."""
        limit = self.cfg.max_consecutive_invalid_actions
        exhausted = attempts >= limit
        if exhausted and epoch == self._goal_epoch:
            self.sim.preempt_motion(reason="invalid_action")
        self._record_vlm_update(
            kind="fast",
            sim_t=self._sim_time_s(),
            latency_ms=self.llm.last_ttft_ms,
            actions_text=f"{executed} | invalid_action" if executed else "invalid_action",
        )
        await self._emit("action.invalid", epoch=epoch, step=step, attempts=attempts, limit=limit)
        return exhausted

    # ------------------------------------------------------------------ Core Dual-Mode Goal Loop
    async def _run_goal(
        self,
        goal: str,
        *,
        epoch: int,
        preempted: bool,
    ) -> dict[str, Any]:
        step = 0
        burst_steps = 0
        active_plan = ""
        prev_action_summary = ""
        burst_results: list[RuaActionResult] = []
        invalid_attempts = 0
        final_status = "max_steps"

        try:
            while step < self.cfg.max_steps_per_goal:
                if self._cancel_event.is_set() or epoch != self._goal_epoch:
                    final_status = "preempted"
                    break
                step += 1

                frame_bundle, image_paths = await self._capture_and_archive(f"e{epoch}_s{step}_fast")
                self._update_realtime_metrics(goal)
                fast_prompt = fast_action_prompt(
                    goal=goal,
                    observation=self._execution_observation(frame_bundle),
                    step=step,
                    max_steps=self.cfg.max_steps_per_goal,
                    preempted=preempted and step == 1,
                    recent_actions=prev_action_summary,
                    feedback=await self._with_advice(active_plan, step),
                    invalid_attempts=invalid_attempts,
                )

                parser = RuaLineParser(stop_on_error=True)
                raw_chunks: list[str] = []
                streamed_cmds: list[RuaCommand] = []
                step_results: list[RuaActionResult] = []
                cmd_queue: asyncio.Queue[RuaCommand | None] = asyncio.Queue()

                self._sync_hud(
                    phase=f"VLM 推理更新 #{self._vlm_update_count + 1}",
                    phase_color="purple",
                    current_action="等待模型输出下一批动作...",
                )

                worker = asyncio.create_task(
                    self._execute_stream(cmd_queue, step_results, epoch, step),
                    name=f"rua-exec-{epoch}-{step}",
                )
                try:
                    async for delta in self.llm.stream_fast_action(fast_prompt, image_paths):
                        if self._cancel_event.is_set() or epoch != self._goal_epoch:
                            break
                        raw_chunks.append(delta)
                        await self._emit("llm.delta", epoch=epoch, step=step, delta=delta)
                        for cmd in parser.feed(delta):
                            streamed_cmds.append(cmd)
                            cmd_queue.put_nowait(cmd)
                    if not self._cancel_event.is_set() and epoch == self._goal_epoch:
                        for cmd in parser.flush():
                            streamed_cmds.append(cmd)
                            cmd_queue.put_nowait(cmd)
                        if streamed_cmds and not parser.invalid:
                            non_say = [c.raw for c in streamed_cmds if c.verb != "say"]
                            self._record_vlm_update(
                                kind="fast",
                                sim_t=self._sim_time_s(),
                                latency_ms=self.llm.last_ttft_ms,
                                actions_text=" ; ".join(non_say or [c.raw for c in streamed_cmds]),
                            )
                    cmd_queue.put_nowait(None)
                    await worker
                except asyncio.CancelledError:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    self.history.log_actions(
                        epoch=epoch,
                        step=step,
                        raw_text="".join(raw_chunks),
                        results=step_results,
                        ttft_ms=self.llm.last_ttft_ms,
                    )
                    raise
                except Exception:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    raise

                raw_text = "".join(raw_chunks).strip()
                self.history.log_actions(
                    epoch=epoch,
                    step=step,
                    raw_text=raw_text,
                    results=step_results,
                    ttft_ms=self.llm.last_ttft_ms,
                )

                if (
                    self._cancel_event.is_set()
                    or epoch != self._goal_epoch
                    or any(r.preempted for r in step_results)
                ):
                    final_status = "preempted"
                    break

                burst_results.extend(step_results)
                had_physical = any(
                    r.command.verb
                    in (
                        "pick_pixel",
                        "place_pixel",
                        "drop_pixel",
                        "goto_pixel",
                        "move",
                        "move_delta",
                        "grip",
                        "home",
                    )
                    for r in step_results
                )
                if had_physical and self.cfg.post_action_settle_s > 0:
                    try:
                        await asyncio.wait_for(
                            self._cancel_event.wait(), timeout=self.cfg.post_action_settle_s
                        )
                        final_status = "preempted"
                        break
                    except asyncio.TimeoutError:
                        pass

                if step_results:
                    # Complete lines before a malformed suffix may have already moved the arm.
                    prev_action_summary = "; ".join(
                        f"{r.command.raw} -> {'OK' if r.ok else 'ERR:' + (r.error or '?')}"
                        for r in step_results
                    )
                if parser.invalid or not step_results:
                    invalid_attempts += 1
                    if await self._invalid_action(
                        epoch=epoch,
                        step=step,
                        attempts=invalid_attempts,
                        executed=prev_action_summary if step_results else "",
                    ):
                        final_status = "invalid_action"
                        break
                    continue

                invalid_attempts = 0
                burst_steps += 1
                fast_done = any(r.command.verb == "done" for r in step_results)
                fast_escalated = any(r.command.verb == "escalate" for r in step_results)
                had_err = any(not r.ok for r in step_results)
                hit_burst_cap = burst_steps >= self.cfg.fast_burst_max_steps
                no_action = all(r.command.verb in ("noop", "say") for r in step_results)

                should_reflect = (
                    fast_done
                    or fast_escalated
                    or had_err
                    or hit_burst_cap
                    or no_action
                    or (step >= self.cfg.max_steps_per_goal)
                )
                if not should_reflect:
                    active_plan = ""
                    continue

                if fast_done and not self.cfg.reflect_on_done:
                    final_status = "completed"
                    break

                # ---- SLOW REFLECTOR / VISUAL VERIFIER ----
                self._sync_hud(
                    phase="视觉验收 (Reflect)",
                    phase_color="purple",
                    current_action="慢思考视觉核验终态...",
                )
                await self._emit("reflect.started", epoch=epoch, step=step)
                ref_bundle, ref_images = await self._capture_and_archive(f"e{epoch}_s{step}_reflect")
                exec_lines = (
                    "\n".join(
                        f"- {r.command.raw} -> {'OK' if r.ok else 'ERR: ' + str(r.error)}"
                        for r in burst_results
                    )
                    or "- (no actions executed)"
                )
                ref_prompt = reflection_prompt(
                    goal=goal,
                    observation=self._execution_observation(ref_bundle),
                    step=step,
                    recent_actions=exec_lines,
                )
                reflection = await self.llm.reflect_low_thinking(ref_prompt, ref_images)
                self._last_reflection = reflection
                self.history.log_reflection(epoch=epoch, step=step, reflection=reflection)
                ref_summary = (
                    f"视觉验收通过 ({reflection.reason[:42]})"
                    if reflection.task_completed
                    else f"继续调整 ({reflection.next_action_plan[:42]})"
                )
                self._record_vlm_update(
                    kind="reflect",
                    sim_t=self._sim_time_s(),
                    latency_ms=reflection.elapsed_ms,
                    actions_text=ref_summary,
                    label="#R",
                )
                await self._emit("reflect.done", epoch=epoch, step=step, **reflection.to_dict())

                burst_results = []
                burst_steps = 0
                if reflection.task_completed and not reflection.should_continue:
                    final_status = "completed"
                    break
                if not reflection.should_continue:
                    final_status = "stopped_by_reflector"
                    break
                active_plan = reflection.next_action_plan

            if epoch == self._goal_epoch and not self._cancel_event.is_set():
                self._state = "idle"
                completed_flag = final_status == "completed"
                hud_goal = goal if goal.isascii() else f"RUA Goal #{epoch}"
                self.sim.set_hud(
                    f"DuplexRUA | {hud_goal}",
                    "COMPLETED" if completed_flag else final_status.upper(),
                    completed=completed_flag,
                )
                bench = self._update_realtime_metrics(goal)
                bench_sum = (bench.get("goal_eval") or {}).get("summary", "")
                self._sync_hud(
                    phase="任务完成 · 验收通过" if completed_flag else f"已结束 ({final_status})",
                    phase_color="green" if completed_flag else "idle",
                    current_action=f"完成: {bench_sum}" if completed_flag else final_status,
                )
                await self._emit(
                    "goal.finished",
                    epoch=epoch,
                    goal=goal,
                    status=final_status,
                    steps=step,
                    benchmark=bench,
                )
            return {
                "epoch": epoch,
                "goal": goal,
                "status": final_status,
                "steps": step,
                "benchmark": self.sim.get_benchmark_eval(goal),
            }
        except asyncio.CancelledError:
            return {"epoch": epoch, "goal": goal, "status": "preempted", "steps": step}
        except Exception as exc:
            if epoch == self._goal_epoch:
                self.sim.preempt_motion(reason="goal_error")
            self._state = "idle"
            self.history.log_note(f"ERROR epoch={epoch}: {exc}")
            await self._emit("error", epoch=epoch, message=str(exc))
            return {"epoch": epoch, "goal": goal, "status": "error", "error": str(exc), "steps": step}

    # ------------------------------------------------------------------ Async Receding-Horizon Delta Loop
    def _delta_observation(self, bundle: RuaFrameBundle | None, tool: ToolState) -> str:
        text = self._execution_observation(bundle)
        project = getattr(self.sim, "project_front", None)
        if bundle is not None and callable(project) and len(tool.xyz) == 3:
            # Project the tool column, never a scene object. Height samples
            # illustrate parallax independently of the task or support.
            x, y, _ = tool.xyz
            references = []
            for z in (0.0, 0.05, 0.10):
                u, v = project((x, y, z))
                references.append(f"z={z:.2f}:({u:.0f},{v:.0f})")
            text += "\nFront (U,V) of current tool XY at heights in m: " + " ".join(references)
        return text

    async def _run_goal_delta(
        self,
        goal: str,
        *,
        epoch: int,
        preempted: bool,
    ) -> dict[str, Any]:
        """~1.5 Hz asynchronous receding-horizon ``move_delta`` visual-servoing loop.

        Overlaps VLM inference with continuous 30 Hz physical motion: each ``move_delta``
        immediately overwrites the 30 Hz servo target without waiting for completion so
        the arm glides smoothly while the next visual update is inferred in parallel.
        """
        step = 0
        max_steps = self.cfg.max_steps_per_goal
        active_plan = ""
        prev_cmd_str = ""
        recent_cmds: list[str] = []
        active_move_fut: Any = None
        servo = DeltaServo(self.cfg.delta_max_step_m)
        limited = False
        last_grip: GripRecord | None = None
        last_frame_seq = -1
        invalid_attempts = 0
        final_status = "max_steps"

        try:
            while step < max_steps:
                if self._cancel_event.is_set() or epoch != self._goal_epoch:
                    final_status = "preempted"
                    break
                tick_t0 = time.perf_counter()
                step += 1

                # Grab latest rendered frame bundle without blocking the physical motion.
                moving_at_capture = active_move_fut is not None and not active_move_fut.done()
                bundle = self.sim.get_latest_frames()
                if limited and not moving_at_capture:
                    # A completed motion future can precede publication of its
                    # last JPEG. Never commit a grip based on the older cache.
                    earliest = time.time()
                    bundle = await asyncio.to_thread(self.sim.request_fresh_frames, 0.8)
                    if (
                        bundle is None
                        or bundle.seq <= last_frame_seq
                        or not math.isfinite(bundle.wall_ts)
                        or bundle.wall_ts < earliest
                        or not bundle.d435_jpeg
                        or not bundle.wrist_jpeg
                    ):
                        await self._emit("error", epoch=epoch, message="No fresh view after limited move")
                        final_status = "action_failed"
                        break
                    limited = False
                elif step == 1 or bundle is None or bundle.seq == last_frame_seq:
                    bundle = await asyncio.to_thread(self.sim.request_fresh_frames, 0.25) or bundle
                self._validate_execution_frame(bundle)
                if bundle is not None:
                    last_frame_seq = bundle.seq
                    saved = self.history.save_frame_bundle(bundle, label=f"e{epoch}_d{step}")
                    image_paths = saved.image_paths
                else:
                    image_paths = []

                obs_proprio = self._observation_proprio(bundle)
                tool = ToolState.from_pose(obs_proprio)
                self._update_realtime_metrics(goal)
                obs_tcp = list(obs_proprio.get("eef_pose", {}).get("position", [0.45, 0.00, 0.25]))
                obs_gap = float(obs_proprio.get("gripper", {}).get("gap_mm", 85.0))
                stalled = servo.blocked or servo.stalled(self._sim_time_s(), obs_tcp)
                caution = (
                    f"No progress along {stalled} after repeated moves. Do not push further. "
                    "Check contact, clearance and alignment. Lift clear if obstructed."
                    if stalled
                    else ""
                )
                grip_history = last_grip.feedback(obs_tcp[2]) if last_grip else ""
                # The next JPEG can still predate the last successful gripper command.
                closed = tool.grip > 0 or (last_grip is not None and last_grip.closed)
                reference = servo.reference_feedback(step, obs_tcp[2], closed=closed)
                feedback = "\n".join(filter(None, (active_plan, grip_history, reference, caution)))
                unproject = getattr(self.sim, "unproject_front", None)
                if (
                    not callable(unproject)
                    or bundle is None
                    or not bundle.d435_jpeg
                    or bundle.proprio is None
                    or len(tool.xyz) != 3
                ):
                    unproject = None
                delta_prompt = fast_action_prompt(
                    goal=goal,
                    observation=self._delta_observation(bundle, tool),
                    step=step,
                    max_steps=max_steps,
                    preempted=preempted and step == 1,
                    recent_actions=" -> ".join(recent_cmds[-2:]),
                    feedback=await self._with_advice(feedback, step, tool=tool),
                    invalid_attempts=invalid_attempts,
                    delta_limit_m=self.cfg.delta_max_step_m,
                    image_delta=unproject is not None,
                    gripper_closed=closed,
                    check_placement=last_grip is not None
                    and (not last_grip.closed or last_grip.lowered(obs_tcp[2])),
                )

                raw_chunks: list[str] = []
                async for delta_tok in self.llm.stream_fast_action(delta_prompt, image_paths):
                    if self._cancel_event.is_set() or epoch != self._goal_epoch:
                        break
                    raw_chunks.append(delta_tok)
                    await self._emit("llm.delta", epoch=epoch, step=step, delta=delta_tok)
                if self._cancel_event.is_set() or epoch != self._goal_epoch:
                    final_status = "preempted"
                    break
                # Validate the complete delta turn before dispatching any part of it.
                cmd = parse_delta_turn("".join(raw_chunks), obs_tcp, unproject, gripper_closed=closed)
                if (
                    cmd is None
                    or cmd.verb not in ("move_delta", "grip", "done", "home", "wait")
                    or (cmd.verb == "move_delta" and "gripper" in cmd.args)
                ):
                    self.history.log_actions(
                        epoch=epoch,
                        step=step,
                        raw_text="".join(raw_chunks),
                        results=[],
                        ttft_ms=self.llm.last_ttft_ms,
                    )
                    invalid_attempts += 1
                    if await self._invalid_action(epoch=epoch, step=step, attempts=invalid_attempts):
                        final_status = "invalid_action"
                        break
                    continue

                invalid_attempts = 0
                live_tcp = list(self.sim.get_proprioception().get("eef_pose", {}).get("position", obs_tcp))
                clock = self._sim_time_s()
                was_blocked = servo.blocked
                blocked = servo.check_progress(clock, live_tcp)
                if blocked and not was_blocked:
                    # Detect a jam before a no-op can overwrite the stalled motion.
                    self.sim.preempt_motion(reason="delta_stalled")
                    active_move_fut = None
                    await self._emit(
                        "action.result",
                        epoch=epoch,
                        step=step,
                        verb="move_delta",
                        raw=prev_cmd_str,
                        ok=False,
                        error="delta_stalled",
                        axis=blocked,
                    )
                if blocked and cmd.verb in ("grip", "done"):
                    active_plan = "Motion stopped. A corrected move_delta must succeed first."
                    continue
                # Clamp incremental 6-DoF delta to safe smooth receding-horizon step size.
                if cmd.verb == "move_delta":
                    self._mark_first_physical_action()
                    requested = [cmd.args[axis] for axis in ("dx", "dy", "dz")]
                    droll = max(-20.0, min(20.0, float(cmd.args.get("droll_deg", 0.0))))
                    dpitch = max(-20.0, min(20.0, float(cmd.args.get("dpitch_deg", 0.0))))
                    dyaw = max(-20.0, min(20.0, float(cmd.args.get("dyaw_deg", 0.0))))
                    if blocked and requested["XYZ".index(blocked[1])] * (1 if blocked[0] == "+" else -1) > 0:
                        active_plan = f"Repeated {blocked} move rejected. Send a corrected move_delta."
                        continue
                    motion_step = servo.resolve(obs_tcp, live_tcp, requested)
                    if blocked and math.hypot(*motion_step.travel) < 0.002:
                        active_plan = "Motion stopped. Correct the blocked move with a clear translation."
                        continue
                    if "image_target" in cmd.args:
                        servo.note_reference(step, *cmd.args["image_target"])
                    servo.record(clock, live_tcp, motion_step)
                    tx, ty, tz = motion_step.target
                    dx, dy, dz = motion_step.travel
                    limited = motion_step.limited
                    cmd_txt = (
                        f"move_delta {dx:+.3f} {dy:+.3f} {dz:+.3f} {droll:+.1f} {dpitch:+.1f} {dyaw:+.1f}"
                    )
                    prev_cmd_str = cmd_txt
                    recent_cmds.append(cmd_txt)

                    self._record_vlm_update(
                        kind="fast",
                        sim_t=self._sim_time_s(),
                        latency_ms=self.llm.last_ttft_ms,
                        actions_text=cmd_txt,
                    )
                    await self._emit(
                        "action.emit",
                        epoch=epoch,
                        step=step,
                        raw=cmd_txt,
                        verb="move_delta",
                        requested_xyz=requested,
                        image_target=cmd.args.get("image_target"),
                        limited=limited,
                        args={
                            "dx": round(dx, 4),
                            "dy": round(dy, 4),
                            "dz": round(dz, 4),
                            "droll_deg": round(droll, 2),
                            "dpitch_deg": round(dpitch, 2),
                            "dyaw_deg": round(dyaw, 2),
                        },
                    )
                    holding = 42.0 <= obs_gap < 60.0
                    if self._preemptions > 0:
                        ph = "6D Delta 伺服 · 搬运叠放" if holding else "6D Delta 伺服 · 转向趋近"
                        col = "amber" if holding else "cyan"
                    else:
                        ph = "6D Delta 伺服 · 搬运中" if holding else "6D Delta 伺服 · 趋近中"
                        col = "blue"
                    self._sync_hud(
                        phase=ph,
                        phase_color=col,
                        current_action=cmd_txt,
                    )
                    # Fire-and-overwrite asynchronously in full 6-DoF so the arm glides continuously!
                    delta_max_steps = 45 if self.cfg.scene == "conveyor" else 80
                    active_move_fut = self.sim.submit_move_pose(
                        tx,
                        ty,
                        tz,
                        droll_deg=droll,
                        dpitch_deg=dpitch,
                        dyaw_deg=dyaw,
                        speed_scale=self.cfg.delta_speed_scale,
                        max_steps=delta_max_steps,
                    )
                    self.history.log_actions(
                        epoch=epoch,
                        step=step,
                        raw_text="".join(raw_chunks).strip(),
                        results=[RuaActionResult(command=cmd, ok=True, elapsed_ms=0.0)],
                        ttft_ms=self.llm.last_ttft_ms,
                    )
                    active_plan = (
                        "Previous travel was limited. Reassess the remaining offset from this view."
                        if limited
                        else ""
                    )
                    # Small cadence floor so rapid ticks still let the arm advance smoothly.
                    rem = self.cfg.delta_min_period_s - (time.perf_counter() - tick_t0)
                    if rem > 0:
                        try:
                            await asyncio.wait_for(self._cancel_event.wait(), timeout=rem)
                            final_status = "preempted"
                            break
                        except asyncio.TimeoutError:
                            pass
                    continue

                # A superseding move can stream immediately. Before acting on its outcome,
                # wait for the final servo result (bounded by the motion's own step budget).
                if cmd.verb in ("grip", "done") and active_move_fut is not None:
                    motion = await asyncio.wrap_future(active_move_fut)
                    if motion.get("preempted"):
                        final_status = "preempted"
                        break
                    if not motion.get("ok", True) or motion.get("reached") is False:
                        # Keep blocking grip/done until a replacement motion succeeds.
                        error = motion.get("error") or "motion_not_reached"
                        active_plan = (
                            f"Previous move failed ({error}). Reassess the latest observation and "
                            f"send a corrected move_delta before {cmd.verb}."
                        )
                        await self._emit(
                            "action.result",
                            epoch=epoch,
                            step=step,
                            verb="move_delta",
                            raw=prev_cmd_str,
                            ok=False,
                            error=error,
                            detail=motion,
                        )
                        continue
                    active_move_fut = None
                    if limited and moving_at_capture:
                        active_plan = "Limited move settled. Recheck alignment before grip or done."
                        continue

                if cmd.verb == "grip":
                    grip_cmd = float(cmd.args["command"])
                    grip_txt = "grip grasp" if grip_cmd > 0 else "grip open"
                    prev_cmd_str = grip_txt
                    recent_cmds.append(grip_txt)
                    self._record_vlm_update(
                        kind="fast",
                        sim_t=self._sim_time_s(),
                        latency_ms=self.llm.last_ttft_ms,
                        actions_text=grip_txt,
                    )
                    await self._emit(
                        "action.emit", epoch=epoch, step=step, raw=grip_txt, verb="grip", args=cmd.args
                    )
                    self._sync_hud(
                        phase="Delta 伺服 · 闭合抓取" if grip_cmd > 0 else "Delta 伺服 · 松开释放",
                        phase_color="amber",
                        current_action=grip_txt,
                    )
                    res = await self._execute_command(cmd, epoch=epoch)
                    await self._emit("action.result", epoch=epoch, step=step, **res.to_dict())
                    if res.preempted:
                        final_status = "preempted"
                        break
                    if not res.ok:
                        final_status = "action_failed"
                        break
                    servo = DeltaServo(self.cfg.delta_max_step_m)
                    if last_grip is None or last_grip.closed != (grip_cmd > 0):
                        pose = self.sim.get_proprioception().get("eef_pose", {}).get("position", obs_tcp)
                        last_grip = GripRecord(step, grip_cmd > 0, pose[2])
                    active_plan = ""
                    continue

                if cmd.verb == "done":
                    self._record_vlm_update(
                        kind="fast",
                        sim_t=self._sim_time_s(),
                        latency_ms=self.llm.last_ttft_ms,
                        actions_text=cmd.raw,
                    )
                    await self._emit(
                        "action.emit", epoch=epoch, step=step, raw=cmd.raw, verb="done", args=cmd.args
                    )
                    if not self.cfg.reflect_on_done:
                        final_status = "completed"
                        break
                    self._sync_hud(
                        phase="视觉验收 (Reflect)",
                        phase_color="purple",
                        current_action="慢思考视觉核验终态...",
                    )
                    await self._emit("reflect.started", epoch=epoch, step=step)
                    ref_bundle, ref_images = await self._capture_and_archive(f"e{epoch}_d{step}_reflect")
                    ref_prompt = reflection_prompt(
                        goal=goal,
                        observation=self._execution_observation(ref_bundle),
                        step=step,
                        recent_actions="; ".join(recent_cmds[-8:]),
                    )
                    reflection = await self.llm.reflect_low_thinking(ref_prompt, ref_images)
                    self._last_reflection = reflection
                    self.history.log_reflection(epoch=epoch, step=step, reflection=reflection)
                    ref_summary = (
                        f"视觉验收通过 ({reflection.reason[:42]})"
                        if reflection.task_completed
                        else f"继续调整 ({reflection.next_action_plan[:42]})"
                    )
                    self._record_vlm_update(
                        kind="reflect",
                        sim_t=self._sim_time_s(),
                        latency_ms=reflection.elapsed_ms,
                        actions_text=ref_summary,
                        label="#R",
                    )
                    await self._emit("reflect.done", epoch=epoch, step=step, **reflection.to_dict())
                    if reflection.task_completed and not reflection.should_continue:
                        final_status = "completed"
                        break
                    if not reflection.should_continue:
                        final_status = "stopped_by_reflector"
                        break
                    active_plan = reflection.next_action_plan
                    continue

                if cmd.verb == "home":
                    active_move_fut = None
                    limited = False
                    servo = DeltaServo(self.cfg.delta_max_step_m)
                    last_grip = None
                res = await self._execute_command(cmd, epoch=epoch)
                await self._emit("action.result", epoch=epoch, step=step, **res.to_dict())
                if res.preempted:
                    final_status = "preempted"
                    break
                if not res.ok:
                    final_status = "action_failed"
                    break

            if final_status in ("max_steps", "action_failed") and epoch == self._goal_epoch:
                self.sim.preempt_motion(reason=final_status)
            if epoch == self._goal_epoch and not self._cancel_event.is_set():
                self._state = "idle"
                completed_flag = final_status == "completed"
                hud_goal = goal if goal.isascii() else f"RUA Goal #{epoch}"
                self.sim.set_hud(
                    f"DuplexRUA | {hud_goal}",
                    "COMPLETED" if completed_flag else final_status.upper(),
                    completed=completed_flag,
                )
                bench = self._update_realtime_metrics(goal)
                bench_sum = (bench.get("goal_eval") or {}).get("summary", "")
                self._sync_hud(
                    phase="任务完成 · 验收通过" if completed_flag else f"已结束 ({final_status})",
                    phase_color="green" if completed_flag else "idle",
                    current_action=f"完成: {bench_sum}" if completed_flag else final_status,
                )
                await self._emit(
                    "goal.finished",
                    epoch=epoch,
                    goal=goal,
                    status=final_status,
                    steps=step,
                    benchmark=bench,
                )
            return {
                "epoch": epoch,
                "goal": goal,
                "status": final_status,
                "steps": step,
                "benchmark": self.sim.get_benchmark_eval(goal),
            }
        except asyncio.CancelledError:
            return {"epoch": epoch, "goal": goal, "status": "preempted", "steps": step}
        except Exception as exc:
            if epoch == self._goal_epoch:
                self.sim.preempt_motion(reason="goal_error")
            self._state = "idle"
            self.history.log_note(f"ERROR epoch={epoch}: {exc}")
            await self._emit("error", epoch=epoch, message=str(exc))
            return {"epoch": epoch, "goal": goal, "status": "error", "error": str(exc), "steps": step}
