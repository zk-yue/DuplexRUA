"""DuplexRUA runtime for streaming actions, visual feedback and preemption.

The reference task prompts include RGB frames and robot state. Ground-truth
object poses stay in the adapter for scoring and scripted switching triggers.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .commands import is_home_command
from .history import RuaHistoryStore
from .interfaces import PreemptibleSim, RuaLLM
from .parser import RuaLineParser
from .types import (
    CONVEYOR_PRESET_COMMANDS,
    DEFAULT_PRESET_COMMANDS,
    RuaActionResult,
    RuaCommand,
    RuaEvent,
    RuaFrameBundle,
    RuaReflection,
    format_ts,
)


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


class RuaRuntime:
    """Async dual-mode streaming & preemptible robot control runtime."""

    def __init__(
        self,
        sim: PreemptibleSim,
        llm: RuaLLM,
        *,
        history: RuaHistoryStore | None = None,
        cfg: RuaRuntimeConfig | None = None,
    ):
        self.sim = sim
        self.llm = llm
        self.history = history or RuaHistoryStore()
        self.cfg = cfg or RuaRuntimeConfig()

        self._state: str = "idle"  # idle | running | stopping
        self._goal_epoch: int = 0
        self._current_goal: str | None = None
        self._active_task: asyncio.Task[dict[str, Any]] | None = None
        self._scenario_task: asyncio.Task[dict[str, Any]] | None = None
        self._cancel_event = asyncio.Event()
        self._last_interrupt_summary: str = ""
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
        ctrl_fn = getattr(self.sim, "submit_conveyor_control", None)
        if not callable(ctrl_fn):
            return {"supported": False}
        res = await asyncio.wrap_future(ctrl_fn(running=running, speed=speed))
        await self._emit("conveyor.updated", **res)
        return res

    # ------------------------------------------------------------------ Lifecycle & Preemption
    async def start(self) -> None:
        await self.llm.start()
        self.sim.set_hud("DuplexRUA (1:1 Realtime · Vision-Only)", "IDLE", completed=False)
        self._sync_hud(phase="待机", phase_color="idle", current_action="等待指令")
        await self._emit("runtime.ready", model=self.llm.model, session_id=self.history.session_id)

    def _cancel_background_scenario(self) -> None:
        # A manual command can arrive even before a scheduled scenario starts.
        # The scenario's own two calls to switch_command must not cancel it.
        task = self._scenario_task
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    async def stop_current(self, reason: str = "user_stop") -> float:
        """Immediately preempt any active LLM turn and physical robot motion."""
        t0 = time.perf_counter()
        self._cancel_background_scenario()
        self._cancel_event.set()
        self.sim.preempt_motion(reason=reason)
        await self.llm.interrupt_active_turn()
        task = self._active_task
        if task is not None and not task.done():
            self._state = "stopping"
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._active_task = None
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

        self._cancel_background_scenario()
        prev_goal = self._current_goal
        preempted = self._active_task is not None and not self._active_task.done()
        preempt_ms: float | None = None
        if preempted:
            self._preemptions += 1
            preempt_ms = await self.stop_current(reason="superseded_by_new_command")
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
        self._goals_started += 1
        self._cancel_event.clear()
        self._current_goal = goal
        self._state = "running"
        self._last_reflection = None
        self._reset_realtime_metrics()
        if self.cfg.scene == "conveyor" and not is_home_command(goal):
            ctrl_fn = getattr(self.sim, "submit_conveyor_control", None)
            if callable(ctrl_fn):
                await asyncio.wrap_future(ctrl_fn(running=True))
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
            (
                self._run_goal_delta(
                    goal, epoch=epoch, source=source, preempted_from=prev_goal if preempted else None
                )
                if self.cfg.control_mode == "delta"
                else self._run_goal(
                    goal, epoch=epoch, source=source, preempted_from=prev_goal if preempted else None
                )
            ),
            name=f"rua-goal-{epoch}",
        )
        if wait:
            return await self._active_task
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
        """Stop active goal, reset UR5 + cubes, and allocate a clean Codex thread."""
        if self._scenario_task is not None and not self._scenario_task.done():
            self._scenario_task.cancel()
            await asyncio.gather(self._scenario_task, return_exceptions=True)
            self._scenario_task = None
        await self.stop_current(reason="scene_reset")
        self._last_interrupt_summary = ""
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
        await self.llm.reset_thread()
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

    # ------------------------------------------------------------------ Internal execution helpers
    async def _capture_and_archive(self, label: str) -> tuple[RuaFrameBundle | None, list[str]]:
        bundle = await asyncio.to_thread(self.sim.request_fresh_frames, 0.8)
        if bundle is None:
            bundle = self.sim.get_latest_frames()
        if bundle is None:
            return None, []
        saved = self.history.save_frame_bundle(bundle, label=label)
        paths = [p for p in (saved.d435_path, saved.wrist_path) if p]
        return saved, paths

    def _observation_proprio(self, bundle: RuaFrameBundle | None) -> dict[str, Any]:
        # JPEG encoding and VLM inference run asynchronously with the physics loop.
        if bundle is not None and bundle.proprio is not None:
            return bundle.proprio
        return self.sim.get_proprioception()

    def _format_proprio_block(self, bundle: RuaFrameBundle | None) -> str:
        """Format ONLY real-world deployable 6-DoF proprioception (zero cube coordinates)."""
        p = self._observation_proprio(bundle)
        eef = p.get("eef_pose", {})
        pos = eef.get("position", [0.45, 0.00, 0.25])
        yaw = eef.get("yaw_deg", 0.0)
        rpy = eef.get("rpy_deg", [0.0, 0.0, yaw])
        grip = p.get("gripper", {})
        timing = p.get("timing", {})
        gap_mm = grip.get("gap_mm", 85.0)
        grip_cmd = grip.get("command", -1.0)
        # "grasp" closes to ~40 mm in free space. Gap alone cannot confirm a grasp.
        if gap_mm >= 60.0:
            grip_hint = "OPEN"
        elif gap_mm < 42.0:
            grip_hint = "LIKELY EMPTY — verify in Wrist Cam"
        else:
            grip_hint = "POSSIBLE CONTACT — verify the cube in Wrist Cam"
        return (
            f"Robot 6-DoF Proprioception (real-world sensors only; NO oracle cube poses):\n"
            f"- EEF 6D Pose: pos=({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}) m, "
            f"rpy_deg=(roll={rpy[0]:+.1f}, pitch={rpy[1]:+.1f}, yaw={rpy[2]:+.1f})\n"
            f"- Robotiq Gripper: gap={gap_mm:.1f} mm (cmd={grip_cmd:.2f}) -> {grip_hint}\n"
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
            self.sim.preempt_motion(reason="task_cancelled")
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

    # ------------------------------------------------------------------ Core Dual-Mode Goal Loop
    async def _run_goal(
        self,
        goal: str,
        *,
        epoch: int,
        source: str,
        preempted_from: str | None = None,
    ) -> dict[str, Any]:
        step = 0
        burst_steps = 0
        active_plan = ""
        prev_action_summary = ""
        burst_results: list[RuaActionResult] = []
        final_status = "max_steps"

        try:
            while step < self.cfg.max_steps_per_goal:
                if self._cancel_event.is_set() or epoch != self._goal_epoch:
                    final_status = "preempted"
                    break
                step += 1
                burst_steps += 1

                frame_bundle, image_paths = await self._capture_and_archive(f"e{epoch}_s{step}_fast")
                self._update_realtime_metrics(goal)
                proprio_block = self._format_proprio_block(frame_bundle)

                interrupt_block = ""
                if step == 1 and (preempted_from or self._last_interrupt_summary):
                    interrupt_block = (
                        f"PREEMPTION NOTICE: The user JUST switched commands mid-execution!\n"
                        f"- Superseded previous goal (STOP working on it): {preempted_from or 'previous task'}\n"
                        f"- Last state before switch: {self._last_interrupt_summary or 'arm halted cleanly in place'}\n"
                        "Inspect Image 2 (Wrist Cam) and gripper_gap_mm first: if holding a different cube, "
                        "set it gently onto a clear empty tabletop spot before picking the new target cube.\n"
                    )
                    self._last_interrupt_summary = ""

                plan_block = f"Planner next_action_plan: {active_plan}\n" if active_plan else ""
                prev_block = f"Previous step actions: {prev_action_summary}\n" if prev_action_summary else ""
                if self.cfg.scene == "conveyor":
                    frame_note = (
                        f"Attached Images (seq={frame_bundle.seq} @ {frame_bundle.ts_str}): "
                        "Image 1 = Front D435 (640x480 with 80px ruler; GREEN crosshair = TCP projection on z=0.081m belt cube-top when open, z=0.045m when holding), "
                        "Image 2 = Wrist Cam (CYAN crosshair = same reference point).\n"
                        if frame_bundle is not None
                        else ""
                    )
                else:
                    frame_note = (
                        f"Attached Images (seq={frame_bundle.seq} @ {frame_bundle.ts_str}): "
                        "Image 1 = Front D435 (640x480 with 80px pixel ruler), "
                        "Image 2 = Wrist Cam (cyan marks the TCP projection on the z=0.045m plane).\n"
                        if frame_bundle is not None
                        else ""
                    )

                fast_prompt = (
                    f"[MODE: FAST_ACTION]\n"
                    f"Timestamp: {format_ts()}\n"
                    f"ACTIVE USER GOAL ({source}): {goal}\n"
                    f"Step: {step}/{self.cfg.max_steps_per_goal} "
                    f"(fast {burst_steps}/{self.cfg.fast_burst_max_steps})\n"
                    f"{interrupt_block}"
                    f"{frame_note}"
                    f"{proprio_block}\n"
                    f"{prev_block}"
                    f"{plan_block}"
                    "Stream 1 to 4 coherent plain-text robot commands for the next phase "
                    '(or `done "..."` only if visually confirmed complete). No prose or markdown.'
                )

                parser = RuaLineParser()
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
                        non_say = [c.raw for c in streamed_cmds if c.verb != "say"]
                        summary_cmds = " ; ".join(non_say or [c.raw for c in streamed_cmds]) or "noop"
                        self._record_vlm_update(
                            kind="fast",
                            sim_t=self._sim_time_s(),
                            latency_ms=self.llm.last_ttft_ms,
                            actions_text=summary_cmds,
                        )
                    cmd_queue.put_nowait(None)
                    await worker
                except asyncio.CancelledError:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    executed = [r.command.raw for r in step_results if r.command.verb != "noop"]
                    self._last_interrupt_summary = (
                        f"Executed before preemption: {'; '.join(executed)}"
                        if executed
                        else "Preempted while model was planning"
                    )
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
                    executed = [r.command.raw for r in step_results if r.command.verb != "noop"]
                    self._last_interrupt_summary = (
                        f"Executed before preemption: {'; '.join(executed)}"
                        if executed
                        else "Preempted before action execution"
                    )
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

                prev_action_summary = "; ".join(
                    f"{r.command.raw} -> {'OK' if r.ok else 'ERR:' + (r.error or '?')}" for r in step_results
                )
                fast_done = any(r.command.verb == "done" for r in step_results)
                fast_escalated = any(r.command.verb == "escalate" for r in step_results)
                had_err = any(not r.ok for r in step_results)
                hit_burst_cap = burst_steps >= self.cfg.fast_burst_max_steps
                no_action = not step_results or all(r.command.verb in ("noop", "say") for r in step_results)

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
                ref_proprio = self._format_proprio_block(ref_bundle)
                exec_lines = (
                    "\n".join(
                        f"- {r.command.raw} -> {'OK' if r.ok else 'ERR: ' + str(r.error)}"
                        for r in burst_results
                    )
                    or "- (no actions executed)"
                )
                verify_criteria = (
                    "Visually verify from Image 1 and Image 2 whether the CURRENT ACTIVE GOAL is truly "
                    "completed (requested cube resting stably inside the green-bordered front Drop Zone, "
                    "no cube still held, gripper open & retreated above z>=0.14m). "
                    if self.cfg.scene == "conveyor"
                    else (
                        "Visually verify from Image 1 and Image 2 whether the CURRENT ACTIVE GOAL is truly "
                        "completed (correct cube stacked stably, no wrong cube held, gripper open & retreated). "
                    )
                )
                ref_prompt = (
                    f"[MODE: LOW_THINK_REFLECT]\n"
                    f"Timestamp: {format_ts()}\n"
                    f"CURRENT ACTIVE GOAL: {goal}\n"
                    f"Completed fast step: {step}\n"
                    f"Actions executed in this burst:\n{exec_lines}\n"
                    f"Attached Images (seq={ref_bundle.seq if ref_bundle else 0}): "
                    "Image 1 = Front D435 (640x480 with 80px pixel ruler), "
                    "Image 2 = Wrist Cam (640x480).\n"
                    f"{ref_proprio}\n"
                    f"{verify_criteria}"
                    "Return strict JSON: {task_completed, should_continue, next_action_plan, reason}."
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
    async def _run_goal_delta(
        self,
        goal: str,
        *,
        epoch: int,
        source: str,
        preempted_from: str | None = None,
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
        last_frame_seq = -1
        final_status = "max_steps"

        try:
            while step < max_steps:
                if self._cancel_event.is_set() or epoch != self._goal_epoch:
                    final_status = "preempted"
                    break
                tick_t0 = time.perf_counter()
                step += 1

                # Grab latest rendered frame bundle without blocking the physical motion.
                bundle = self.sim.get_latest_frames()
                if step == 1 or bundle is None or bundle.seq == last_frame_seq:
                    bundle = await asyncio.to_thread(self.sim.request_fresh_frames, 0.25) or bundle
                if bundle is not None:
                    last_frame_seq = bundle.seq
                    saved = self.history.save_frame_bundle(bundle, label=f"e{epoch}_d{step}")
                    image_paths = [p for p in (saved.d435_path, saved.wrist_path) if p]
                else:
                    image_paths = []

                obs_proprio = self._observation_proprio(bundle)
                self._update_realtime_metrics(goal)
                obs_tcp = list(obs_proprio.get("eef_pose", {}).get("position", [0.45, 0.00, 0.25]))
                obs_gap = float(obs_proprio.get("gripper", {}).get("gap_mm", 85.0))
                proprio_block = self._format_proprio_block(bundle)

                interrupt_block = ""
                if step == 1 and (preempted_from or self._last_interrupt_summary):
                    interrupt_block = (
                        f"PREEMPTION NOTICE: User JUST switched goal from `{preempted_from}` to `{goal}`!\n"
                        "Immediately steer with `move_delta` toward the NEW target cube "
                        "(or safely drop held wrong cube first if visible in Wrist Cam).\n"
                    )
                    self._last_interrupt_summary = ""

                plan_block = f"Reflector advice: {active_plan}\n" if active_plan else ""
                prev_block = (
                    f"Recent commands (oldest->newest): {' -> '.join(recent_cmds[-6:])}\n"
                    if recent_cmds
                    else ""
                )
                if self.cfg.scene == "conveyor":
                    delta_prompt = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()} | Delta tick {step}/{max_steps}\n"
                        f"ACTIVE GOAL ({source}): {goal}\n"
                        f"{interrupt_block}"
                        "Image 1 = Front D435 (GREEN crosshair = TCP shadow on z=0.081m belt cube-top when open, "
                        "or z=0.045m drop-zone plane when holding). "
                        "Image 2 = Wrist Cam (CYAN crosshair = same reference point).\n"
                        f"{proprio_block}\n"
                        f"{prev_block}"
                        f"{plan_block}"
                        "FIRST check Image 1: if the target cube is ALREADY inside the green-bordered front Drop Zone "
                        'with gripper open (gap>60mm) and z>=0.145m, emit `done "..."` immediately! '
                        "Otherwise output EXACTLY ONE 6-DoF line: "
                        "`move_delta DX DY DZ DROLL DPITCH DYAW` (metres & degrees, max +-0.12m / +-20deg; "
                        "remember to lead the moving cube slightly along +Y while descending to z=0.069m!), "
                        "`grip grasp`, or `grip open`."
                    )
                else:
                    delta_prompt = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()} | Delta tick {step}/{max_steps}\n"
                        f"ACTIVE GOAL ({source}): {goal}\n"
                        f"{interrupt_block}"
                        f"Image 1 = Front D435 (GREEN crosshair = your TCP shadow at z=0.045m). "
                        f"Image 2 = Wrist Cam (CYAN crosshair = same TCP shadow at z=0.045m).\n"
                        f"{proprio_block}\n"
                        f"{prev_block}"
                        f"{plan_block}"
                        "FIRST check Image 1: if the goal cube is ALREADY stacked on the base cube with "
                        'gripper open (gap>60mm) and z>=0.145m, emit `done "..."` immediately! '
                        "Otherwise output EXACTLY ONE 6-DoF line: "
                        "`move_delta DX DY DZ DROLL DPITCH DYAW` (metres & degrees, max +-0.12m / +-20deg), "
                        "`grip grasp`, or `grip open`."
                    )

                parser = RuaLineParser()
                raw_chunks: list[str] = []
                parsed_cmds: list[RuaCommand] = []
                async for delta_tok in self.llm.stream_fast_action(delta_prompt, image_paths):
                    if self._cancel_event.is_set() or epoch != self._goal_epoch:
                        break
                    raw_chunks.append(delta_tok)
                    await self._emit("llm.delta", epoch=epoch, step=step, delta=delta_tok)
                    parsed_cmds.extend(parser.feed(delta_tok))
                if self._cancel_event.is_set() or epoch != self._goal_epoch:
                    final_status = "preempted"
                    break
                parsed_cmds.extend(parser.flush())

                cmd = next((c for c in parsed_cmds if c.verb != "say"), None)
                say_cmd = next((c for c in parsed_cmds if c.verb == "say"), None)
                if say_cmd is not None:
                    self._last_say = str(say_cmd.args.get("text", "")).strip()
                    await self._emit("assistant.say", epoch=epoch, text=self._last_say)

                if cmd is None:
                    self._record_vlm_update(
                        kind="fast",
                        sim_t=self._sim_time_s(),
                        latency_ms=self.llm.last_ttft_ms,
                        actions_text="noop",
                    )
                    continue

                # Clamp incremental 6-DoF delta to safe smooth receding-horizon step size.
                if cmd.verb == "move_delta":
                    self._mark_first_physical_action()
                    if "gripper" in cmd.args:
                        active_plan = (
                            "Send move_delta alone. Use a separate grip command after reaching the pose."
                        )
                        continue
                    lim = self.cfg.delta_max_step_m
                    dx = max(-lim, min(lim, float(cmd.args.get("dx", 0.0))))
                    dy = max(-lim, min(lim, float(cmd.args.get("dy", 0.0))))
                    dz = max(-lim, min(lim, float(cmd.args.get("dz", 0.0))))
                    droll = max(-20.0, min(20.0, float(cmd.args.get("droll_deg", 0.0))))
                    dpitch = max(-20.0, min(20.0, float(cmd.args.get("dpitch_deg", 0.0))))
                    dyaw = max(-20.0, min(20.0, float(cmd.args.get("dyaw_deg", 0.0))))
                    # Symmetric 3D receding-horizon target update: prevent stale obs_tcp
                    # from yanking any axis (X, Y, or Z) backward after VLM inference latency.
                    live_tcp = list(
                        self.sim.get_proprioception().get("eef_pose", {}).get("position", obs_tcp)
                    )

                    def _receding_axis(obs_v: float, live_v: float, d_v: float) -> float:
                        if abs(d_v) < 1e-6:
                            return live_v
                        obs_t = obs_v + d_v
                        if d_v > 0.0:
                            return max(obs_t, live_v)
                        return min(obs_t, live_v)

                    tx = _receding_axis(obs_tcp[0], live_tcp[0], dx)
                    ty = _receding_axis(obs_tcp[1], live_tcp[1], dy)
                    tz = _receding_axis(obs_tcp[2], live_tcp[2], dz)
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
                    active_plan = ""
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
                        if self.cfg.scene == "conveyor" and error == "motion_timeout":
                            active_plan = (
                                f"Previous move failed ({error}): gripper likely touched a moving cube edge "
                                f"or belt. Lift slightly (+Z +0.05m) and lead +Y ahead of the cube before "
                                f"descending again and emitting {cmd.verb}."
                            )
                        else:
                            active_plan = f"Previous move failed ({error}). Send a corrected move_delta before {cmd.verb}."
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
                    verify_delta_criteria = (
                        "Visually verify from Image 1 and Image 2 whether the CURRENT ACTIVE GOAL is truly "
                        "completed (requested cube resting stably inside the green-bordered front Drop Zone, "
                        "no cube still held, gripper open & retreated above z>=0.14m). "
                        if self.cfg.scene == "conveyor"
                        else (
                            "Visually verify from Image 1 and Image 2 whether the CURRENT ACTIVE GOAL is truly "
                            "completed (correct cube stacked stably, no wrong cube held, gripper open & retreated). "
                        )
                    )
                    ref_prompt = (
                        f"[MODE: LOW_THINK_REFLECT]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"CURRENT ACTIVE GOAL: {goal}\n"
                        f"Recent delta actions: {'; '.join(recent_cmds[-8:])}\n"
                        f"{self._format_proprio_block(ref_bundle)}\n"
                        f"{verify_delta_criteria}"
                        "Return strict JSON: {task_completed, should_continue, next_action_plan, reason}."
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

                # Do not let a stray absolute move or pixel macro bypass delta limits.
                if cmd.verb not in ("home", "wait", "noop"):
                    active_plan = "Use one move_delta, grip or done command."
                    continue
                if cmd.verb == "home":
                    active_move_fut = None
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
            self._last_interrupt_summary = (
                f"Preempted after delta ticks: {'; '.join(recent_cmds[-3:])}"
                if recent_cmds
                else "Preempted while planning"
            )
            return {"epoch": epoch, "goal": goal, "status": "preempted", "steps": step}
        except Exception as exc:
            if epoch == self._goal_epoch:
                self.sim.preempt_motion(reason="goal_error")
            self._state = "idle"
            self.history.log_note(f"ERROR epoch={epoch}: {exc}")
            await self._emit("error", epoch=epoch, message=str(exc))
            return {"epoch": epoch, "goal": goal, "status": "error", "error": str(exc), "steps": step}
