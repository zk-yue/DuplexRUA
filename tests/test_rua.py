"""Offline unit tests for the DuplexRUA runtime and the Isaac reference adapter."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
import requests

from duplex_rua import prompts
from duplex_rua.commands import resolve_plane_z
from duplex_rua.deepseek_client import DeepSeekRuaClient, DeepSeekRuaConfig, load_dotenv_file
from duplex_rua.history import RuaHistoryStore
from duplex_rua.parser import RuaLineParser, parse_rua_action_line
from duplex_rua.reflection import REFLECTION_OUTPUT_SCHEMA, parse_reflection_json
from duplex_rua.runtime import RuaRuntime, RuaRuntimeConfig
from duplex_rua.server import RuaHttpServer
from duplex_rua.types import RuaFrameBundle, RuaPlan, RuaReflection
from isaac.control.server import encode_rgb_jpeg
from isaac.rua.camera_calib import (
    PLANE_Z_PRESETS,
    annotate_d435_for_vlm,
    annotate_wrist_for_vlm,
    pixel_to_world_xy,
    world_to_pixel,
)
from isaac.rua.goals import detect_held_cube, evaluate_rua_goal, parse_rua_goal
from isaac.tasks.rgb_stack_spec import CUBE_SIZE


def test_camera_calibration_roundtrip_and_vlm_overlays():
    for plane_name, pz in PLANE_Z_PRESETS.items():
        xyz = (0.48, -0.07, pz)
        u, v = world_to_pixel(xyz)
        assert 0.0 < u < 640.0 and 0.0 < v < 480.0, plane_name
        rx, ry = pixel_to_world_xy(u, v, plane_z=pz)
        assert rx == pytest.approx(xyz[0], abs=1e-4)
        assert ry == pytest.approx(xyz[1], abs=1e-4)

    img = np.full((480, 640, 3), 120, dtype=np.uint8)
    d435_ann = annotate_d435_for_vlm(img, last_target_uv=(320, 240))
    wrist_ann = annotate_wrist_for_vlm(img)
    assert d435_ann.shape == (480, 640, 3) and not np.array_equal(d435_ann, img)
    assert wrist_ann.shape == (480, 640, 3) and not np.array_equal(wrist_ann, img)


def test_rua_streaming_line_parser():
    parser = RuaLineParser()
    chunks = [
        '- say "开始抓取红色物块"\n',
        "goto_pixel 270 295 z=0.145 plane=top grip=",
        "open\n",
        "move 0.99 -0.80 0.033 yaw=10.5\n",
        "move_delta 0.01 -0.02 0.11 dyaw=5\n",
        "grip grasp steps=18\n",
        "wait 300\n",
        "home\n",
        'done "finished"',
    ]
    cmds = []
    for ch in chunks:
        cmds.extend(parser.feed(ch))
    cmds.extend(parser.flush())

    assert [c.verb for c in cmds] == [
        "say",
        "goto_pixel",
        "move",
        "move_delta",
        "grip",
        "wait",
        "home",
        "done",
    ]
    assert cmds[0].args["text"] == "开始抓取红色物块"
    assert cmds[1].args["u"] == 270.0 and cmds[1].args["v"] == 295.0 and cmds[1].args["plane_z"] == CUBE_SIZE
    assert cmds[1].args["gripper"] == -1.0
    # Out-of-bounds move must be clamped to safe workspace limits.
    assert cmds[2].args["x"] == 0.68 and cmds[2].args["y"] == -0.35 and cmds[2].args["yaw_deg"] == 10.5
    assert cmds[3].args["dx"] == 0.01 and cmds[3].args["dyaw_deg"] == 5.0
    assert cmds[4].args["command"] == 0.12 and cmds[4].args["steps"] == 18
    assert cmds[5].args["ms"] == 300
    assert parse_rua_action_line("```text") is None


def test_pixel_commands_require_finite_numeric_planes():
    cmd = parse_rua_action_line("pick_pixel 300 220 plane=0.057 z=0.049")
    assert cmd is not None and cmd.args["plane_z"] == 0.057 and cmd.args["z"] == 0.049
    for invalid in ("nan", "inf", "-inf", "1e999"):
        assert parse_rua_action_line(f"pick_pixel 300 220 plane={invalid}") is None
        with pytest.raises(ValueError):
            resolve_plane_z(float(invalid))


def test_rua_goal_evaluator_and_held_cube_detector():
    p_pair = parse_rua_goal("把红色放到绿色物块上")
    assert p_pair.kind == "pair_on" and p_pair.upper == "red" and p_pair.lower == "green"

    p_pair_en = parse_rua_goal("Put the blue cube on top of the green cube")
    assert p_pair_en.kind == "pair_on" and p_pair_en.upper == "blue" and p_pair_en.lower == "green"

    assert parse_rua_goal("从下到上依次为红、绿、蓝").kind == "stack3"
    assert parse_rua_goal("把所有方块放回桌面").kind == "unstack_all"
    assert parse_rua_goal("回到初始位置").kind == "home"

    id_q = np.array([1.0, 0.0, 0.0, 0.0])
    z0 = CUBE_SIZE * 0.5
    poses_mid_grasp = {
        "red": (np.array([0.46, -0.10, 0.145]), id_q),
        "green": (np.array([0.46, 0.01, z0]), id_q),
        "blue": (np.array([0.46, 0.14, z0]), id_q),
    }
    assert detect_held_cube(poses_mid_grasp, (0.46, -0.10, 0.155), gripper_gap_m=0.045) == "red"
    assert detect_held_cube(poses_mid_grasp, (0.46, -0.10, 0.155), gripper_gap_m=0.085) is None

    poses_blue_on_green = {
        "red": (np.array([0.46, -0.12, z0]), id_q),
        "green": (np.array([0.46, 0.01, z0]), id_q),
        "blue": (np.array([0.462, 0.011, z0 + CUBE_SIZE]), id_q),
    }
    ev_ok = evaluate_rua_goal(
        "把蓝色放到绿色物块上", poses_blue_on_green, tcp_pos=(0.46, 0.01, 0.22), gripper_gap_m=0.085
    )
    assert ev_ok.completed is True
    assert json.loads(json.dumps(ev_ok.metrics))["target_pos"] == [0.462, 0.011, 0.0675]

    ev_not_red = evaluate_rua_goal(
        "把红色放到绿色物块上", poses_blue_on_green, tcp_pos=(0.46, 0.01, 0.22), gripper_gap_m=0.085
    )
    assert ev_not_red.completed is False


def test_parse_reflection_json():
    ref = parse_reflection_json(
        '```json\n{"task_completed": true, "should_continue": false, "next_action_plan": "", "reason": "ok"}\n```',
        elapsed_ms=123.4,
    )
    assert ref.task_completed is True and ref.should_continue is False and ref.elapsed_ms == 123.4
    for invalid in (
        '{"task_completed": "false", "should_continue": false}',
        '{"task_completed": false, "should_continue": 0}',
        "{}",
    ):
        with pytest.raises(ValueError, match="JSON boolean"):
            parse_reflection_json(invalid)


class _FakePreemptibleSim:
    """Deterministic offline fake for RealtimeUr5Sim supporting preemption testing."""

    def __init__(self):
        self.tcp = [0.45, 0.20, 0.25]
        self.yaw_deg = 0.0
        self.gripper_cmd = -1.0
        self.gap_m = 0.085
        self.preempt_calls = 0
        self.active_future: concurrent.futures.Future | None = None
        self.holding_red = False
        self.blue_on_green = False
        self._seq = 0
        img = np.full((60, 80, 3), 140, dtype=np.uint8)
        self._jpg = encode_rgb_jpeg(img)

    def set_hud(self, header: str, status: str, *, completed: bool = False) -> None:
        pass

    def preempt_motion(self, reason: str = "goal_switched") -> int:
        self.preempt_calls += 1
        if self.active_future is not None and not self.active_future.done():
            self.active_future.set_result({"ok": True, "preempted": True, "reached": False, "steps_taken": 3})
        return self.preempt_calls

    def _finish_soon(self, delay_s: float = 0.02, cb=None) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self.active_future = fut

        def _worker():
            time.sleep(delay_s)
            if not fut.done():
                if cb:
                    cb()
                fut.set_result({"ok": True, "preempted": False, "reached": True, "steps_taken": 5})

        threading.Thread(target=_worker, daemon=True).start()
        return fut

    def submit_move_pose(self, x, y, z, **kwargs):
        def _apply():
            self.tcp = [float(x), float(y), float(z)]
            if kwargs.get("yaw_deg") is not None:
                self.yaw_deg = float(kwargs["yaw_deg"])

        # Slow move on the initial red pickup so preemption catches it mid-flight.
        delay = 0.35 if abs(z - 0.145) < 0.01 and not self.holding_red else 0.02
        return self._finish_soon(delay_s=delay, cb=_apply)

    def submit_goto_pixel(self, u, v, z, **kwargs):
        wx, wy = pixel_to_world_xy(u, v, plane_z=kwargs.get("plane_z", CUBE_SIZE))
        return self.submit_move_pose(wx, wy, z, **kwargs)

    def submit_move_delta(self, dx, dy, dz, **kwargs):
        return self.submit_move_pose(self.tcp[0] + dx, self.tcp[1] + dy, self.tcp[2] + dz, **kwargs)

    def submit_gripper(self, command, *, steps=16):
        def _apply():
            self.gripper_cmd = float(command)
            if self.gripper_cmd > 0:
                self.gap_m = 0.045
                self.holding_red = True
            else:
                self.gap_m = 0.085
                self.holding_red = False
                self.blue_on_green = True

        return self._finish_soon(delay_s=0.02, cb=_apply)

    def submit_go_home(self):
        return self.submit_move_pose(0.45, 0.20, 0.25, yaw_deg=0.0)

    def submit_reset(self, *, seed=None, randomize_cubes=True):
        self.holding_red = False
        self.blue_on_green = False
        self.gap_m = 0.085
        self.gripper_cmd = -1.0
        self.tcp = [0.45, 0.20, 0.25]
        return self._finish_soon(delay_s=0.01)

    def get_proprioception(self) -> dict[str, Any]:
        return {
            "eef_pose": {"position": list(self.tcp), "yaw_deg": self.yaw_deg},
            "gripper": {
                "gap_m": self.gap_m,
                "gap_mm": round(self.gap_m * 1000.0, 1),
                "command": self.gripper_cmd,
                "is_open": self.gap_m > 0.06,
            },
            "timing": {
                "step_dt_ms": 33.33,
                "avg_step_ms": 33.33,
                "realtime_factor": 1.0,
                "sim_time_s": 1.5,
                "step_count": 45,
                "realtime_sync": True,
            },
            "last_target_uv": None,
        }

    def get_benchmark_eval(self, goal_text: str) -> dict[str, Any]:
        id_q = np.array([1.0, 0.0, 0.0, 0.0])
        z0 = CUBE_SIZE * 0.5
        poses = {
            "red": (np.array([0.46, -0.12, 0.145 if self.holding_red else z0]), id_q),
            "green": (np.array([0.46, 0.01, z0]), id_q),
            "blue": (
                np.array([0.46, 0.01, z0 + CUBE_SIZE]) if self.blue_on_green else np.array([0.46, 0.14, z0]),
                id_q,
            ),
        }
        ev = evaluate_rua_goal(goal_text, poses, tcp_pos=self.tcp, gripper_gap_m=self.gap_m)
        return {
            "held_cube": "red" if self.holding_red else None,
            "goal_eval": {
                "kind": ev.kind,
                "completed": ev.completed,
                "summary": ev.summary,
                "metrics": ev.metrics,
            },
        }

    def get_latest_frames(self) -> RuaFrameBundle:
        self._seq += 1
        return RuaFrameBundle(
            d435_jpeg=self._jpg,
            wrist_jpeg=self._jpg,
            d435_vlm_jpeg=self._jpg,
            wrist_vlm_jpeg=self._jpg,
            seq=self._seq,
            sim_time_s=1.5,
        )

    def request_fresh_frames(self, timeout_s: float = 0.8) -> RuaFrameBundle:
        return self.get_latest_frames()


class _MockRuaLLM:
    def __init__(self):
        self.model = "gpt-6.1-terra-mock"
        self.last_ttft_ms = 5.0
        self.prompts_seen: list[str] = []
        self.interrupt_calls = 0
        self.turn_num = 0

    async def start(self) -> None:
        pass

    async def reset_thread(self) -> None:
        self.turn_num = 0

    async def interrupt_active_turn(self) -> bool:
        self.interrupt_calls += 1
        return True

    async def stream_fast_action(
        self, prompt_text: str, image_paths: list[str] | None = None
    ) -> AsyncIterator[str]:
        self.prompts_seen.append(prompt_text)
        self.turn_num += 1
        if "把红色放到绿色物块上" in prompt_text:
            for line in (
                'say "抓取红色物块"\n',
                "goto_pixel 270 295 z=0.145 plane=top\n",
                "grip grasp\n",
                "wait 2000\n",
            ):
                yield line
                await asyncio.sleep(0.01)
            return
        # Switched goal: put blue on green!
        for line in (
            'say "已切换目标：改为把蓝色放到绿色物块上"\n',
            "goto_pixel 425 310 z=0.080 plane=top\n",
            "grip open\n",
            'done "蓝色已放到绿色上"\n',
        ):
            yield line
            await asyncio.sleep(0.01)

    async def reflect_low_thinking(
        self, prompt_text: str, image_paths: list[str] | None = None
    ) -> RuaReflection:
        self.prompts_seen.append(prompt_text)
        return RuaReflection(
            task_completed=True,
            should_continue=False,
            next_action_plan="",
            reason="Visually confirmed blue on green.",
            elapsed_ms=10.0,
        )

    async def aclose(self) -> None:
        pass


def _parallel_runtime(tmp_path, sim, fast, planner, mode):
    return RuaRuntime(
        sim,
        fast,
        planner=planner,
        history=RuaHistoryStore(runs_dir=tmp_path),
        cfg=RuaRuntimeConfig(
            control_mode=mode,
            planner_interval_s=0.01,
            delta_min_period_s=0.02,
            post_action_settle_s=0,
            reflect_on_done=False,
        ),
    )


@pytest.mark.parametrize("mode", ["primitive", "delta"])
@pytest.mark.parametrize("fail", [False, True])
def test_parallel_planner_never_blocks_fast_actions_and_publishes_only_finished_advice(tmp_path, mode, fail):
    async def run():
        started, release, published = asyncio.Event(), asyncio.Event(), asyncio.Event()
        advice = "Check clearance on the left"
        sim = _FakePreemptibleSim()

        class Planner(_MockRuaLLM):
            active = peak = 0

            async def plan(self, prompt_text, image_paths):
                self.prompts_seen.append(prompt_text)
                self.images = image_paths
                self.active += 1
                self.peak = max(self.peak, self.active)
                try:
                    if started.is_set():
                        await asyncio.Future()  # Further requests stay pending until the goal finishes.
                    started.set()
                    await release.wait()
                    if fail:
                        raise RuntimeError("temporary planner failure")
                    return RuaPlan(advice)
                finally:
                    self.active -= 1

        class Fast(_MockRuaLLM):
            async def stream_fast_action(self, prompt_text, image_paths):
                self.prompts_seen.append(prompt_text)
                if len(self.prompts_seen) == 1:
                    await started.wait()
                elif len(self.prompts_seen) == 2:
                    # Motion was dispatched and a second turn began while the first plan was pending.
                    assert sim.active_future is not None and planner.active == 1
                    release.set()
                    await published.wait()
                yield "move_delta 0.01 0 0" if len(self.prompts_seen) < 3 else "done"

        fast, planner = Fast(), Planner()
        runtime = _parallel_runtime(tmp_path, sim, fast, planner, mode)
        event = "planner.error" if fail else "planner.updated"
        runtime.on_event(lambda ev: published.set() if ev.kind == event else None)
        await runtime.start()
        result = await runtime.switch_command("move the tool", source="private_trigger", wait=True)
        assert result["status"] == "completed"
        assert planner.peak == 1 and planner.active == 0
        assert len(planner.images) == 2 and "move the tool" in planner.prompts_seen[0]
        assert all(
            field not in planner.prompts_seen[0] for field in ("private_trigger", "held_cube", "target_pos")
        )
        assert [advice in p for p in fast.prompts_seen] == [False, False, not fail]
        await runtime.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("mode", ["primitive", "delta"])
@pytest.mark.parametrize("scenario", [False, True])
def test_planner_can_stop_inflight_motion_and_fast_inference(tmp_path, mode, scenario):
    async def run():
        moving, streaming, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class MovingArm(_FakePreemptibleSim):
            def submit_move_pose(self, *args, **kwargs):
                self.active_future = concurrent.futures.Future()
                moving.set()
                return self.active_future

        class Fast(_MockRuaLLM):
            async def stream_fast_action(self, prompt_text, image_paths):
                if not moving.is_set():
                    yield "move_delta 0.01 0 0\n"
                    if mode == "delta":
                        return  # Delta dispatches at end of stream, then starts another fast turn.
                    yield "grip open\n"  # The queued release must not run after an emergency stop.
                streaming.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()

        class Planner(_MockRuaLLM):
            async def plan(self, prompt_text, image_paths):
                await moving.wait()
                await streaming.wait()
                return RuaPlan("", emergency_stop=True, reason="Imminent collision")

        sim, fast = MovingArm(), Fast()
        sim.gripper_cmd = 0.12
        runtime = _parallel_runtime(tmp_path, sim, fast, Planner(), mode)
        await runtime.start()
        if scenario:
            report = await runtime.run_switch_scenario()
            # A scripted task switch must never restart the arm after the initial goal's stop.
            assert runtime.status()["goals_started"] == 1
            assert report["result"]["status"] in ("planner_stopped", "preempted")
        else:
            result = await runtime.switch_command("move the tool", wait=True)
            assert result["status"] == "planner_stopped"
        assert sim.preempt_calls and sim.active_future.done() and sim.gripper_cmd == 0.12
        assert fast.interrupt_calls and cancelled.is_set()
        assert runtime.status()["state"] == "idle"
        await runtime.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("stop", [False, True])
def test_cancelled_plan_cannot_advise_or_stop_a_replacement_goal(tmp_path, stop):
    async def run():
        first, second, late, cancelled = (asyncio.Event() for _ in range(4))

        class Planner(_MockRuaLLM):
            async def plan(self, prompt_text, image_paths):
                if "old instruction" in prompt_text:
                    first.set()
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        # A transport may finish delivering a response while cancellation is in progress.
                        late.set()
                        return RuaPlan("stale advice", emergency_stop=stop, reason="old hazard")
                second.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()

        class Fast(_MockRuaLLM):
            async def stream_fast_action(self, prompt_text, image_paths):
                if "old instruction" in prompt_text:
                    await asyncio.Future()
                await second.wait()
                assert "stale advice" not in prompt_text
                yield "done"

        runtime = _parallel_runtime(tmp_path, _FakePreemptibleSim(), Fast(), Planner(), "delta")
        events = []
        runtime.on_event(events.append)
        await runtime.start()
        await runtime.switch_command("old instruction")
        await first.wait()
        result = await runtime.switch_command("new instruction", wait=True)
        assert result["status"] == "completed" and result["epoch"] == 2
        assert late.is_set() and cancelled.is_set()
        assert not any(ev.kind in ("planner.updated", "planner.stopped") for ev in events)
        await runtime.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_system_prompts_share_the_same_policy_across_scenes():
    primitive = prompts.system_prompt_for_mode("primitive")
    delta = prompts.system_prompt_for_mode("delta")
    assert primitive == prompts.RUA_SYSTEM_PROMPT == prompts.RUA_CONVEYOR_SYSTEM_PROMPT
    assert delta == prompts.RUA_DELTA_SYSTEM_PROMPT == prompts.RUA_CONVEYOR_DELTA_SYSTEM_PROMPT
    assert "pick_pixel" in primitive and "move_delta" in delta
    combined = (primitive + delta).lower()
    for hint in ("conveyor", "belt", "stack", "cube", "drop zone", "0.069", "0.081"):
        assert hint not in combined
    for field in ("task_completed", "should_continue", "next_action_plan"):
        assert field not in combined


@pytest.mark.parametrize("mode", ["primitive", "delta"])
def test_same_observations_and_goal_produce_scene_independent_prompts(tmp_path, mode):
    class Commands(_MockRuaLLM):
        def __init__(self):
            super().__init__()
            self.planning = asyncio.Event()

        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.prompts_seen.append(prompt_text)
            if not self.planning.is_set():
                self.planning.set()
                await asyncio.Future()  # Preempt the first inference before it returns an action.
            yield "done\n"

    async def capture(scene):
        llm = Commands()
        runtime = RuaRuntime(
            _FakePreemptibleSim(),
            llm,
            history=RuaHistoryStore(runs_dir=tmp_path, session_id=scene),
            cfg=RuaRuntimeConfig(scene=scene, control_mode=mode),
        )
        await runtime.start()
        await runtime.switch_command("old instruction", source=f"{scene}_demo")
        await asyncio.wait_for(llm.planning.wait(), timeout=1)
        # The source may contain private benchmark data.
        result = await runtime.switch_command(
            "move the item", source="scenario_switch:on_grasp(hidden_target)", wait=True
        )
        assert result["status"] == "completed"
        initial, fast, reflect = llm.prompts_seen
        assert "old instruction" in initial and "PREEMPTION NOTICE" not in initial
        assert "PREEMPTION NOTICE" in fast and "FAST_ACTION" in fast
        assert "LOW_THINK_REFLECT" in reflect
        for field in REFLECTION_OUTPUT_SCHEMA["required"]:
            assert field in reflect and field not in initial and field not in fast
        for prompt in (fast, reflect):
            assert "move the item" in prompt and "0.4500" in prompt and "85.0" in prompt
            for hint in ("old instruction", "hidden_target", "cube", "stack", "belt", "drop zone"):
                assert hint not in prompt.lower()
        # Wall-clock timestamps differ between runs even with identical simulated frames.
        return [re.sub(r"\d\d:\d\d:\d\d\.\d{3}", "<time>", p) for p in llm.prompts_seen]

    assert asyncio.run(capture("stack")) == asyncio.run(capture("conveyor"))


@pytest.mark.parametrize("mode", ["primitive", "delta"])
@pytest.mark.parametrize("recover", [False, True])
def test_invalid_action_retries_and_stops_after_three_consecutive_failures(tmp_path, mode, recover):
    reflection = '{"task_completed":true,"should_continue":false,"next_action_plan":"","reason":"ok"}'
    invalid = [reflection, "unrecognized text", ""]
    # A valid motion resets the counter. A command inside malformed JSON must never execute.
    motion = "move_delta 0.01 0 0 0 0 0"
    embedded = '{"next_action_plan":"\ngrip grasp\n"}'
    replies = [*invalid[:2], motion, "", embedded, "done"] if recover else invalid

    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.prompts_seen.append(prompt_text)
            for chunk in replies[len(self.prompts_seen) - 1].splitlines(keepends=True):
                yield chunk

    async def run():
        sim = _FakePreemptibleSim()
        llm = Commands()
        runtime = RuaRuntime(
            sim,
            llm,
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(
                control_mode=mode, post_action_settle_s=0, delta_min_period_s=0, reflect_on_done=False
            ),
        )
        events = []
        runtime.on_event(events.append)
        await runtime.start()
        result = await runtime.switch_command("move the tool", wait=True)
        assert result["status"] == ("completed" if recover else "invalid_action")
        assert len(llm.prompts_seen) == len(replies)
        rejected = [ev.data for ev in events if ev.kind == "action.invalid"]
        assert [ev["attempts"] for ev in rejected] == ([1, 2, 1, 2] if recover else [1, 2, 3])
        assert all(ev["limit"] == 3 for ev in rejected)
        for i, prompt in enumerate(llm.prompts_seen):
            assert "FAST_ACTION" in prompt and "task_completed" not in prompt
            needs_correction = i > 0 and replies[i - 1] != motion
            assert ("Invalid action" in prompt) == needs_correction
        assert sim.gripper_cmd == -1.0
        if recover:
            assert sim.tcp[0] == pytest.approx(0.46)
        else:
            assert sim.preempt_calls > 0 and sim.active_future is None
            assert runtime.get_realtime_metrics()["first_action_latency_ms"] is None

    asyncio.run(run())


def test_primitive_preserves_executed_prefix_and_discards_commands_after_invalid_line(tmp_path):
    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.turn_num += 1
            if self.turn_num == 1:
                yield "move_delta 0.01 0 0\n"
                yield "invalid command\ngrip grasp\n"
            else:
                assert "move_delta 0.01 0 0 -> OK" in prompt_text
                assert "Invalid action" in prompt_text
                yield "done"

    async def run():
        sim = _FakePreemptibleSim()
        runtime = RuaRuntime(
            sim,
            Commands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(post_action_settle_s=0, reflect_on_done=False),
        )
        result = await runtime.switch_command("move the tool", wait=True)
        assert result["status"] == "completed" and result["steps"] == 2
        assert sim.tcp[0] == pytest.approx(0.46)
        assert sim.gripper_cmd == -1.0

    asyncio.run(run())


def test_bad_delta_turns_stop_a_pending_move_without_dispatching_embedded_actions(tmp_path):
    class MovingArm(_FakePreemptibleSim):
        def submit_move_pose(self, *args, **kwargs):
            assert self.active_future is None
            self.active_future = concurrent.futures.Future()
            return self.active_future

    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.turn_num += 1
            yield ["move_delta 0.01 0 0", "move_delta 0.01 0 0\ngrip grasp", "move_delta"][self.turn_num - 1]

    async def run():
        sim = MovingArm()
        runtime = RuaRuntime(
            sim,
            Commands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(
                control_mode="delta", delta_min_period_s=0, max_consecutive_invalid_actions=2
            ),
        )
        result = await asyncio.wait_for(runtime.switch_command("move the tool", wait=True), timeout=2)
        assert result["status"] == "invalid_action" and result["steps"] == 3
        assert sim.active_future.result(timeout=0)["preempted"]
        assert sim.gripper_cmd == -1.0

    asyncio.run(run())


def test_rua_runtime_preemption_and_vision_only_prompt(tmp_path):
    async def _run():
        sim = _FakePreemptibleSim()
        llm = _MockRuaLLM()
        history = RuaHistoryStore(runs_dir=tmp_path, session_id="test_preempt")
        rt = RuaRuntime(sim, llm, history=history, cfg=RuaRuntimeConfig(post_action_settle_s=0.01))
        await rt.start()

        # 1. Start initial command: red on green
        await rt.switch_command("把红色放到绿色物块上", source="preset", wait=False)
        await asyncio.sleep(0.08)

        # 2. Preempt mid-execution to blue on green!
        res = await rt.switch_command("把蓝色放到绿色物块上", source="preset", wait=True)
        assert res["status"] == "completed"
        assert sim.preempt_calls >= 1
        assert llm.interrupt_calls >= 1
        assert rt.status()["preemptions"] == 1
        assert rt.status()["benchmark"]["goal_eval"]["completed"] is True

        # 3. Verify ZERO oracle cube coordinates were ever leaked into LLM prompts.
        assert len(llm.prompts_seen) >= 2
        for prompt in llm.prompts_seen:
            assert "cube_poses" not in prompt
            assert "yaw_mod90_deg" not in prompt
            assert "held_cube" not in prompt
        assert any("PREEMPTION NOTICE" in p for p in llm.prompts_seen)

        # 4. Verify persistent archive files exist.
        assert history.history_path.exists()
        assert history.events_path.exists()
        assert len(list(history.frames_dir.glob("*.jpg"))) >= 2

    asyncio.run(_run())


def test_rua_http_server_and_sse_roundtrip(tmp_path):
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run_loop():
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    th = threading.Thread(target=_run_loop, daemon=True)
    th.start()
    ready.wait()

    sim = _FakePreemptibleSim()
    llm = _MockRuaLLM()
    history = RuaHistoryStore(runs_dir=tmp_path, session_id="test_http")
    rt = RuaRuntime(sim, llm, history=history, cfg=RuaRuntimeConfig(post_action_settle_s=0.01))
    asyncio.run_coroutine_threadsafe(rt.start(), loop).result(timeout=5.0)

    server = RuaHttpServer(rt, loop, host="127.0.0.1", port=0)
    server.start()
    try:
        base = f"http://127.0.0.1:{server.bound_port}"
        sess = requests.Session()
        sess.trust_env = False

        ui = sess.get(f"{base}/", timeout=5)
        assert ui.status_code == 200 and "DuplexRUA" in ui.text

        health = sess.get(f"{base}/api/health", timeout=5).json()
        assert health["ok"] is True and health["model"] == "gpt-6.1-terra-mock"

        jpg = sess.get(f"{base}/api/camera/d435.jpg", timeout=5).content
        assert jpg.startswith(b"\xff\xd8")
        decoded = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape == (60, 80, 3)

        # Verify SSE streams the opening snapshot cleanly.
        with sess.get(f"{base}/api/events", stream=True, timeout=5) as sse:
            assert sse.status_code == 200
            first_data = next(
                ln for ln in sse.iter_lines(chunk_size=1, decode_unicode=True) if ln.startswith("data:")
            )
            payload = json.loads(first_data[len("data:") :].strip())
            assert payload["kind"] == "snapshot" and payload["status"]["model"] == "gpt-6.1-terra-mock"

        # Trigger command switch and stop via HTTP POST.
        r1 = sess.post(f"{base}/api/rua/command", json={"command": "把红色放到绿色物块上"}, timeout=5)
        assert r1.status_code == 200 and r1.json()["status"] == "started"
        time.sleep(0.06)
        r2 = sess.post(f"{base}/api/rua/command", json={"command": "把蓝色放到绿色物块上"}, timeout=5)
        assert r2.status_code == 200 and r2.json()["preempted"] is True

        r_stop = sess.post(f"{base}/api/rua/stop", json={}, timeout=5)
        assert r_stop.status_code == 200 and r_stop.json()["stopped"] is True
    finally:
        server.stop()
        asyncio.run_coroutine_threadsafe(rt.stop_current("test_end"), loop).result(timeout=5.0)
        loop.call_soon_threadsafe(loop.stop)
        th.join(timeout=2.0)


def test_rua_continuous_primitives_parsing_and_mid_macro_preemption(tmp_path):
    parser = RuaLineParser()
    cmds = parser.feed(
        "drop_pixel 160 350\n"
        "pick_pixel 410 315 plane=top\n"
        "place_pixel 330 295 plane=top z=0.080\n"
        "pick 250 280\n"
        "place 330 295 plane=stack2\n"
        "drop 180 340\n"
    )
    assert [c.verb for c in cmds] == [
        "drop_pixel",
        "pick_pixel",
        "place_pixel",
        "pick_pixel",
        "place_pixel",
        "drop_pixel",
    ]
    assert cmds[0].args["plane_z"] == 0.0
    assert cmds[1].args["plane_z"] == CUBE_SIZE
    assert cmds[2].args["z"] == 0.080
    assert cmds[4].args["plane_z"] == pytest.approx(2.0 * CUBE_SIZE)

    # Verify preemption halts inside a multi-phase pick_pixel macro without running remaining sub-ops.
    class _MacroLLM(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.prompts_seen.append(prompt_text)
            if "把红色放到绿色物块上" in prompt_text:
                yield "pick_pixel 270 295 plane=top\n"
                yield "place_pixel 330 295 plane=top\n"
                return
            yield "drop_pixel 160 350\n"
            yield 'done "ok"\n'

    async def _run():
        sim = _FakePreemptibleSim()
        llm = _MacroLLM()
        history = RuaHistoryStore(runs_dir=tmp_path, session_id="test_macro_preempt")
        rt = RuaRuntime(sim, llm, history=history, cfg=RuaRuntimeConfig(post_action_settle_s=0.01))
        await rt.start()
        await rt.switch_command("把红色放到绿色物块上", source="preset", wait=False)
        await asyncio.sleep(0.08)
        res = await rt.switch_command("把蓝色放到绿色物块上", source="preset", wait=True)
        assert res["status"] == "completed"
        assert sim.preempt_calls >= 1
        assert rt.status()["preemptions"] == 1

    asyncio.run(_run())


@pytest.mark.parametrize("method", ["stream_fast_action", "reflect_low_thinking", "plan", "understand"])
def test_provider_errors_do_not_echo_authorization(method):
    def echo_auth(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": request.headers["Authorization"]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(echo_auth)) as http:
            config = DeepSeekRuaConfig(api_key="dummy-credential", base_url="https://example.org/v1")
            client = DeepSeekRuaClient(config, http_client=http)
            with pytest.raises(RuntimeError, match=r"HTTP 401$") as exc:
                response = getattr(client, method)("test", [])
                await (anext(response) if method == "stream_fast_action" else response)
            assert config.api_key not in str(exc.value)

    asyncio.run(run())


def test_deepseek_rua_client_streaming_reflection_and_compaction(tmp_path, monkeypatch):
    env_file = tmp_path / ".env.local"
    env_file.write_text(
        "# comment\nTEST_DS_KEY=sk-from-file\nTEST_DS_EXISTING=ignored\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_DS_EXISTING", "keep-me")
    monkeypatch.delenv("TEST_DS_KEY", raising=False)
    loaded = load_dotenv_file(env_file)
    assert loaded == {"TEST_DS_KEY": "sk-from-file"}
    assert "TEST_DS_EXISTING" not in loaded

    img_path = tmp_path / "frame.jpg"
    img_path.write_bytes(encode_rgb_jpeg(np.full((32, 32, 3), 90, dtype=np.uint8)))

    seen_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        if body.get("stream"):
            sse_lines = [
                'data: {"choices":[{"delta":{"content":"say \\"go\\"\\n"}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"pick_pixel 300 280\\n"}}]}\n\n',
                (
                    'data: {"choices":[],"usage":{"prompt_tokens":120,'
                    '"prompt_cache_hit_tokens":64,"completion_tokens":12}}\n\n'
                ),
                "data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content="".join(sse_lines).encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "task_completed": True,
                                    "should_continue": False,
                                    "next_action_plan": "",
                                    "reason": "verified",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 180, "prompt_cache_hit_tokens": 120},
            },
        )

    async def _run():
        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = DeepSeekRuaClient(
                DeepSeekRuaConfig(
                    api_key="sk-test-only",
                    model="deepseek-flash",
                    max_kept_image_turns=1,
                ),
                http_client=http_client,
            )
            chunks = []
            async for delta in client.stream_fast_action("turn 1", [str(img_path)]):
                chunks.append(delta)
            assert "".join(chunks) == 'say "go"\npick_pixel 300 280\n'
            assert client.last_ttft_ms is not None
            assert client.last_usage["prompt_cache_hit_tokens"] == 64

            # Trigger compaction by adding extra image turns (> max_kept_image_turns + 2 = 3).
            for idx in range(3):
                async for _ in client.stream_fast_action(f"turn {idx + 2}", [str(img_path)]):
                    pass

            ref = await client.reflect_low_thinking("verify", [str(img_path)])
            assert ref.task_completed is True and ref.reason == "verified"

            # Verify fast stream disabled thinking, while reflection requested low effort + json_object.
            assert seen_requests[0]["thinking"] == {"type": "disabled"}
            assert seen_requests[0]["stream"] is True
            assert seen_requests[-1]["reasoning_effort"] == "low"
            assert seen_requests[-1]["response_format"] == {"type": "json_object"}
            # Earlier image turns must have been compacted to text placeholders.
            compacted_msgs = [
                m
                for m in seen_requests[-1]["messages"]
                if m["role"] == "user"
                and isinstance(m["content"], str)
                and "[earlier camera frames compacted]" in m["content"]
            ]
            assert len(compacted_msgs) >= 1

    asyncio.run(_run())


def test_async_recorder_rich_hud_overlay_and_switch_banner(tmp_path):
    from isaac.tasks.video_recorder import AsyncDualViewRecorder

    out_mp4 = tmp_path / "hud_test.mp4"
    rec = AsyncDualViewRecorder(out_mp4, fps=30.0, bar_h=48, footer_h=216)
    img = np.full((480, 640, 3), 110, dtype=np.uint8)
    overlay = {
        "phase": "指令切换 · 重新规划",
        "phase_color": "orange",
        "goal": "把蓝色放到绿色物块上",
        "current_action": "pick_pixel 423 290 [1/4 悬停上方]",
        "model": "deepseek-flash",
        "vlm_update_count": 2,
        "last_ttft_ms": 512.0,
        "last_interval_s": 2.45,
        "tcp": [0.45, -0.02, 0.16],
        "gap_mm": 85.0,
        "rtf": 1.0,
        "switch_info": {
            "sim_t": 2.40,
            "preempt_ms": 0.3,
            "prev_goal": "把红色放到绿色物块上",
            "new_goal": "把蓝色放到绿色物块上",
            "reason": "抓红前转向",
        },
        "update_logs": [
            {"kind": "fast", "line": "#1  t=0.75s (间隔 +0.75s | TTFT 750ms)  输出: pick_pixel 230 290"},
            {"kind": "switch", "line": "⚡  t=2.40s  指令切换 (抢占 0.3ms · 抓红前转向)"},
        ],
    }
    rec.submit_arrays(
        img,
        img,
        step_idx=75,
        sim_t=2.50,
        order_str="R->G->B",
        status="PREEMPTED",
        overlay=overlay,
    )
    rec.close()
    assert rec.written_frames == 1
    cap = cv2.VideoCapture(str(out_mp4))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (480 + 48 + 216, 1280, 3)


def test_rua_async_delta_mode_receding_horizon_and_preemption(tmp_path):
    class _DeltaMockLLM(_MockRuaLLM):
        def __init__(self):
            super().__init__()
            self.blue_tick = 0

        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.prompts_seen.append(prompt_text)
            if "把红色放到绿色物块上" in prompt_text:
                yield "move_delta 0.00 -0.10 -0.04\n"
                await asyncio.sleep(0.02)
                return
            self.blue_tick += 1
            seq = [
                "move_delta 0.00 0.08 0.00\n",
                "grip open\n",
                'done "blue stacked via delta"\n',
            ]
            yield seq[min(self.blue_tick - 1, len(seq) - 1)]
            await asyncio.sleep(0.01)

    async def _run():
        sim = _FakePreemptibleSim()
        llm = _DeltaMockLLM()
        history = RuaHistoryStore(runs_dir=tmp_path, session_id="test_delta_mode")
        rt = RuaRuntime(
            sim,
            llm,
            history=history,
            cfg=RuaRuntimeConfig(control_mode="delta", delta_min_period_s=0.01, max_steps_per_goal=10),
        )
        await rt.start()
        await rt.switch_command("把红色放到绿色物块上", source="preset", wait=False)
        await asyncio.sleep(0.06)
        res = await rt.switch_command("把蓝色放到绿色物块上", source="preset", wait=True)
        assert res["status"] == "completed"
        assert rt.status()["control_mode"] == "delta"
        assert rt.status()["preemptions"] == 1
        assert any(u["kind"] == "fast" and "move_delta" in u["actions"] for u in rt.status()["vlm_updates"])
        assert any(u["kind"] == "switch" for u in rt.status()["vlm_updates"])

    asyncio.run(_run())


def test_rua_6dof_move_and_move_delta_parsing_and_dispatch(tmp_path):
    parser = RuaLineParser()
    cmds = parser.feed(
        "move_delta 0.02 -0.05 0.01 4.5 -3.0 12.0\n"
        "move_delta 0 0 0 droll=-6 dpitch=8 dyaw=-15\n"
        "move 0.45 0.00 0.20 5 -4 30\n"
    )
    assert len(cmds) == 3
    assert cmds[0].args["droll_deg"] == 4.5
    assert cmds[0].args["dpitch_deg"] == -3.0
    assert cmds[0].args["dyaw_deg"] == 12.0
    assert cmds[1].args["droll_deg"] == -6.0
    assert cmds[1].args["dpitch_deg"] == 8.0
    assert cmds[1].args["dyaw_deg"] == -15.0
    assert cmds[2].args["roll_deg"] == 5.0
    assert cmds[2].args["pitch_deg"] == -4.0
    assert cmds[2].args["yaw_deg"] == 30.0

    captured_rot: list[tuple[float, float, float]] = []

    class _Sim6D(_FakePreemptibleSim):
        def submit_move_pose(self, x, y, z, **kwargs):
            captured_rot.append(
                (
                    float(kwargs.get("droll_deg", 0.0)),
                    float(kwargs.get("dpitch_deg", 0.0)),
                    float(kwargs.get("dyaw_deg", 0.0)),
                )
            )
            return super().submit_move_pose(x, y, z, **kwargs)

    class _LLM6D(_MockRuaLLM):
        def __init__(self):
            super().__init__()
            self.k = 0

        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.k += 1
            if self.k == 1:
                yield "move_delta 0.01 -0.02 0.00 3.0 -2.5 10.0\n"
            else:
                yield 'done "6dof ok"\n'

    async def _run():
        sim = _Sim6D()
        rt = RuaRuntime(
            sim,
            _LLM6D(),
            history=RuaHistoryStore(runs_dir=tmp_path, session_id="test_6dof"),
            cfg=RuaRuntimeConfig(control_mode="delta", delta_min_period_s=0.01, reflect_on_done=False),
        )
        await rt.start()
        res = await rt.switch_command("把蓝色放到绿色物块上", wait=True)
        assert res["status"] == "completed"
        assert (3.0, -2.5, 10.0) in captured_rot

    asyncio.run(_run())


def test_failed_approach_stops_macro_and_stream(tmp_path):
    class BlockedSim(_FakePreemptibleSim):
        moves = 0

        def submit_move_pose(self, *args, **kwargs):
            self.moves += 1
            fut = concurrent.futures.Future()
            fut.set_result({"ok": True, "reached": False, "steps_taken": 7})
            return fut

    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            yield "pick_pixel 320 270\ngrip grasp\nplace_pixel 330 270\n"

        async def reflect_low_thinking(self, prompt_text, image_paths=None):
            assert "motion_not_reached" in prompt_text
            return RuaReflection(task_completed=False, should_continue=False, next_action_plan="")

    async def run():
        sim = BlockedSim()
        runtime = RuaRuntime(sim, Commands(), history=RuaHistoryStore(runs_dir=tmp_path))
        await runtime.start()
        res = await runtime.switch_command("pick and stack", wait=True)
        assert res["status"] == "stopped_by_reflector"
        assert sim.moves == 1 and sim.gripper_cmd == -1.0

    asyncio.run(run())


@pytest.mark.parametrize("scene", ["stack", "conveyor"])
def test_delta_uses_frame_pose_and_skips_grip_after_timeout(tmp_path, scene):
    class BlockedSim(_FakePreemptibleSim):
        def get_latest_frames(self):
            bundle = super().get_latest_frames()
            bundle.proprio = self.get_proprioception()
            bundle.proprio["eef_pose"]["position"] = [0.41, 0.0, 0.20]
            return bundle

        def submit_move_pose(self, x, y, z, **kwargs):
            self.target = (x, y, z)
            future = concurrent.futures.Future()
            future.set_result({"ok": False, "reached": False, "error": "motion_timeout"})
            return future

    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.prompts_seen.append(prompt_text)
            self.turn_num += 1
            yield ["move_delta 0.10 0 0\n", "grip grasp\n", "grip grasp\n", "done\n"][self.turn_num - 1]

    async def run():
        sim = BlockedSim()
        sim.tcp = [0.45, 0.04, 0.23]
        llm = Commands()
        runtime = RuaRuntime(
            sim,
            llm,
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(
                scene=scene, control_mode="delta", delta_min_period_s=0.001, max_steps_per_goal=4
            ),
        )
        await runtime.start()
        result = await runtime.switch_command("pick", wait=True)
        assert result["status"] == "max_steps" and result["steps"] == 4
        assert len(llm.prompts_seen) == 4
        for prompt in llm.prompts_seen:
            assert "pos=(0.4100, 0.0000, 0.2000)" in prompt
        for retry in llm.prompts_seen[2:]:
            assert "motion_timeout" in retry
            assert "lead +Y" not in retry and "cube" not in retry.lower()
        # Only X uses the capture-time increment. Zero axes retain their live position.
        assert sim.target == pytest.approx((0.51, 0.04, 0.23))
        assert sim.gripper_cmd == -1.0

    asyncio.run(run())


def test_truncated_grip_never_defaults_to_release():
    parser = RuaLineParser()
    assert parser.feed("grip\nset_gripper steps=8\ngripper command=\ngrip") == []
    assert parser.flush() == []
    assert parse_rua_action_line("grip open").args["command"] == -1.0
    assert parse_rua_action_line("grip command=grasp").args["command"] == 0.12


@pytest.mark.parametrize("calibrated", [True, False])
@pytest.mark.parametrize("suffix,expected_z", [("-0.02", 0.23), ("center", 0.13)])
def test_delta_can_project_a_visual_reference_only_with_calibration_and_frame_pose(
    tmp_path, calibrated, suffix, expected_z
):
    class Sim(_FakePreemptibleSim):
        project_front = staticmethod(world_to_pixel)
        unproject_front = staticmethod(pixel_to_world_xy)

        def get_latest_frames(self):
            frame = super().get_latest_frames()
            if calibrated:
                frame.proprio = self.get_proprioception()
            return frame

        def submit_goto_pixel(self, *args, **kwargs):
            pytest.fail("Delta must never invoke an absolute pixel primitive")

    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.turn_num += 1
            assert ("image_delta enabled" in prompt_text) == calibrated
            if self.turn_num == 1:
                u, v = world_to_pixel((0.48, 0.17, 0.05))
                yield f"image_delta {u} "
                yield f"{v} 0.05 {suffix}"
            else:
                assert ("Invalid action" in prompt_text) != calibrated
                assert ("front estimate" in prompt_text) == calibrated
                yield "done"

    async def run():
        sim = Sim()
        rt = RuaRuntime(
            sim,
            Commands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(control_mode="delta", delta_min_period_s=0, reflect_on_done=False),
        )
        await rt.start()
        result = await rt.switch_command("adjust", wait=True)
        assert result["status"] == "completed"
        assert result["steps"] == (3 if calibrated and suffix == "center" else 2)
        assert sim.tcp == pytest.approx((0.48, 0.17, expected_z) if calibrated else (0.45, 0.20, 0.25))
        assert sim.gripper_cmd == -1.0
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_delta_does_not_aim_a_carried_object_at_the_support_center_even_with_a_stale_frame(tmp_path):
    class Sim(_FakePreemptibleSim):
        unproject_front = staticmethod(pixel_to_world_xy)

        def get_latest_frames(self):
            frame = super().get_latest_frames()
            frame.proprio = self.get_proprioception()
            frame.proprio["gripper"]["command"] = -1
            return frame

    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.turn_num += 1
            if self.turn_num == 1:
                yield "grip grasp"
            elif self.turn_num == 2:
                assert "center is disabled" in prompt_text
                yield "image_delta 320 270 0.05 center"
            else:
                assert "Invalid action format" in prompt_text
                yield "done"

    async def run():
        sim = Sim()
        rt = RuaRuntime(
            sim,
            Commands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(control_mode="delta", delta_min_period_s=0, reflect_on_done=False),
        )
        await rt.start()
        result = await rt.switch_command("hold", wait=True)
        assert result["status"] == "completed" and result["steps"] == 3
        assert sim.tcp == [0.45, 0.20, 0.25] and sim.gripper_cmd > 0
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("decision", ["grip grasp", "done"])
@pytest.mark.parametrize("stale", [False, True])
def test_delta_requires_another_view_after_a_limited_move_in_flight(tmp_path, decision, stale):
    class Sim(_FakePreemptibleSim):
        def request_fresh_frames(self, timeout_s=0.8):
            frame = self.get_latest_frames()
            if stale and self.active_future is not None:
                frame.wall_ts -= 5
            return frame

        def submit_move_pose(self, x, y, z, **kwargs):
            self.active_future = concurrent.futures.Future()
            self.target = (x, y, z)
            return self.active_future

    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.prompts_seen.append(prompt_text)
            turn = len(self.prompts_seen)
            if turn == 1:
                yield "move_delta 0 -0.10 0"
            elif turn == 2:
                sim.active_future.set_result({"preempted": True})
                yield "move_delta 0 0.10 0"
            elif turn == 3:
                assert sim.target == pytest.approx((0.45, 0.25, 0.25))
                assert "travel was limited" in prompt_text
                sim.tcp = list(sim.target)
                sim.active_future.set_result({"ok": True, "reached": True})
                yield decision
            else:
                assert "Limited move settled" in prompt_text and "0.2500" in prompt_text
                yield "done"

    sim = Sim()

    async def run():
        rt = RuaRuntime(
            sim,
            Commands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(control_mode="delta", delta_min_period_s=0, reflect_on_done=False),
        )
        await rt.start()
        result = await rt.switch_command("align", wait=True)
        assert result["status"] == ("action_failed" if stale else "completed") and result["steps"] == 4
        assert sim.gripper_cmd == -1.0
        events = [json.loads(line) for line in rt.history.events_path.read_text().splitlines()]
        moves = [event for event in events if event["kind"] == "action.emit"]
        assert [e["verb"] for e in moves] == ["move_delta", "move_delta"] + ([] if stale else ["done"])
        assert moves[1]["limited"] and moves[1]["requested_xyz"][1] == 0.1
        assert moves[1]["args"]["dy"] == 0.05
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("third", ["move_delta 0 0 -0.02", "move_delta 0 0 0", "grip grasp", "done"])
def test_delta_stops_repeated_pressure_and_requires_a_corrective_move(tmp_path, third):
    class JammedSim(_FakePreemptibleSim):
        clock = 0

        def get_proprioception(self):
            pose = super().get_proprioception()
            pose["timing"]["sim_time_s"] = self.clock
            return pose

        def submit_move_pose(self, x, y, z, **kwargs):
            if z < self.tcp[2]:
                self.active_future = concurrent.futures.Future()
                return self.active_future
            return super().submit_move_pose(x, y, z, **kwargs)

    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            sim.clock += 0.5
            self.turn_num += 1
            if self.turn_num <= 2:
                yield "move_delta 0 0 -0.02"
            elif self.turn_num == 3:
                yield third
            elif self.turn_num == 4:
                assert "No progress along -Z" in prompt_text
                yield "move_delta 0.000001 0 0 0 0 0.001"
            elif self.turn_num == 5:
                yield "grip grasp"
            elif self.turn_num == 6:
                assert "corrected move_delta" in prompt_text
                yield "move_delta 0 0 0.04"
            else:
                await asyncio.sleep(0.04)
                yield "done"

    sim = JammedSim()

    async def run():
        rt = RuaRuntime(
            sim,
            Commands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(control_mode="delta", delta_min_period_s=0, reflect_on_done=False),
        )
        await rt.start()
        result = await rt.switch_command("inspect", wait=True)
        assert result["status"] == "completed" and sim.gripper_cmd == -1.0
        assert sim.preempt_calls == 1 and sim.tcp[2] == pytest.approx(0.29)
        events = [json.loads(line) for line in rt.history.events_path.read_text().splitlines()]
        assert [e["axis"] for e in events if e.get("error") == "delta_stalled"] == ["-Z"]
        assert [e["step"] for e in events if e["kind"] == "action.emit"] == [1, 2, 6, 7]
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_delta_release_memory_survives_motion_window_but_not_a_goal_switch(tmp_path):
    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.prompts_seen.append(prompt_text)
            if "new goal" in prompt_text:
                yield "done"
                return
            self.turn_num += 1
            yield (["grip grasp", "grip open"] + ["move_delta 0 0 0.01"] * 4 + ["done"])[self.turn_num - 1]

    async def run():
        client = Commands()
        rt = RuaRuntime(
            _FakePreemptibleSim(),
            client,
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(control_mode="delta", delta_min_period_s=0, reflect_on_done=False),
        )
        await rt.start()
        await rt.switch_command("transfer", wait=True)
        assert "Gripper opened at step 2" in client.prompts_seen[-1]
        assert "Grasp commanded at step" not in client.prompts_seen[-1]
        await rt.switch_command("new goal", wait=True)
        assert "Gripper opened at step" not in client.prompts_seen[-1]
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_delta_rejects_combined_moves_and_grips(tmp_path):
    class CombinedCommands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.turn_num += 1
            if self.turn_num == 1:
                yield "move_delta 0 0 -0.08 0 0 0 grip=open\n"
            else:
                assert "separate grip" in prompt_text
                yield "move_delta 0.02 0 0 gripper=grasp\n"

    async def run():
        sim = _FakePreemptibleSim()
        runtime = RuaRuntime(
            sim,
            CombinedCommands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(control_mode="delta", max_steps_per_goal=2),
        )
        await runtime.start()
        report = await runtime.switch_command("stack", wait=True)
        assert report["status"] == "max_steps"
        assert sim.active_future is None
        # Primitive mode still allows combined commands.
        assert parse_rua_action_line("move_delta 0 0 0 grip=open").args["gripper"] == -1.0

    asyncio.run(run())


@pytest.mark.parametrize("manual_goal", [None, "manual override"])
def test_direct_demo_does_not_resume_after_stop_or_takeover_during_grasp(tmp_path, manual_goal):
    async def run():
        grasped = asyncio.Event()

        class HeldSim(_FakePreemptibleSim):
            def get_benchmark_eval(self, goal_text):
                grasped.set()
                return {"held_cube": "red"}

        runtime = RuaRuntime(HeldSim(), _MockRuaLLM(), history=RuaHistoryStore(runs_dir=tmp_path))
        await runtime.start()
        demo = asyncio.create_task(runtime.run_switch_scenario(trigger="on_grasp"))
        await asyncio.wait_for(grasped.wait(), timeout=1)
        if manual_goal is None:
            await runtime.stop_current()
        else:
            await runtime.switch_command(manual_goal)
        report = await asyncio.wait_for(demo, timeout=1)
        assert report["result"]["status"] == "preempted"
        assert runtime.status()["current_goal"] == manual_goal
        assert runtime.status()["goals_started"] == (2 if manual_goal else 1)
        await runtime.stop_current()

    asyncio.run(run())


def test_stop_cancels_scheduled_demo_but_allows_next_demo(tmp_path):
    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            yield "wait 1000\n" if "把红色放到绿色物块上" in prompt_text else "done\n"

    async def run():
        runtime = RuaRuntime(
            _FakePreemptibleSim(),
            Commands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(post_action_settle_s=0),
        )
        await runtime.start()
        runtime.start_switch_scenario()
        first = runtime._scenario_task
        await runtime.stop_current()
        await asyncio.gather(first, return_exceptions=True)
        assert runtime.status()["goals_started"] == 0
        runtime.start_switch_scenario(max_wait_s=0.01)
        report = await asyncio.wait_for(runtime._scenario_task, timeout=2)
        assert report["result"]["status"] == "completed"
        assert runtime.status()["goals_started"] == 2 and runtime.status()["preemptions"] == 1

    asyncio.run(run())


@pytest.mark.parametrize("action", ["grip open", "home"])
def test_delta_failed_grip_or_home_aborts_before_done(tmp_path, action):
    class FailedSim(_FakePreemptibleSim):
        def submit_gripper(self, command, *, steps=16):
            future = concurrent.futures.Future()
            future.set_result({"ok": False, "reached": False, "error": "failed"})
            return future

        def submit_go_home(self):
            return self.submit_gripper(-1)

    class Commands(_MockRuaLLM):
        async def stream_fast_action(self, prompt_text, image_paths=None):
            self.turn_num += 1
            yield action if self.turn_num == 1 else "done"

    async def run():
        runtime = RuaRuntime(
            FailedSim(),
            Commands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(control_mode="delta", max_steps_per_goal=2),
        )
        await runtime.start()
        result = await runtime.switch_command("stack", wait=True)
        assert result["status"] == "action_failed" and result["steps"] == 1

    asyncio.run(run())


def test_deepseek_does_not_reuse_other_provider_credentials(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "different-provider")
    assert DeepSeekRuaConfig().resolved().api_key == ""


def test_deepseek_model_and_endpoint_precedence(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://local.example/v1/")
    monkeypatch.setenv("DEEPSEEK_MODEL", "from-env")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-value")
    cfg = DeepSeekRuaConfig().resolved()
    assert cfg.base_url == "https://local.example/v1"
    assert cfg.model == "from-env"
    assert "test-value" not in repr(cfg)
    cfg = DeepSeekRuaConfig(base_url="https://example.org/v1", model="explicit").resolved()
    assert cfg.base_url == "https://example.org/v1"
    assert cfg.model == "explicit"


@pytest.mark.parametrize("replace", [False, True], ids=["stop", "switch"])
def test_pending_conveyor_start_cannot_revive_an_old_goal(tmp_path, replace):
    async def run():
        starting, new_turn = asyncio.Event(), asyncio.Event()
        pending = concurrent.futures.Future()
        pending.set_running_or_notify_cancel()  # The simulator already accepted the start request.

        class Sim(_FakePreemptibleSim):
            def submit_conveyor_control(self, *, running):
                if running and not starting.is_set():
                    starting.set()
                    return pending
                ready = concurrent.futures.Future()
                ready.set_result({"running": running})
                return ready

        class Fast(_MockRuaLLM):
            async def stream_fast_action(self, prompt_text, image_paths=None):
                self.prompts_seen.append(prompt_text)
                if "new goal" in prompt_text:
                    new_turn.set()
                    await asyncio.Future()
                yield "grip grasp\ndone\n"

        sim, fast = Sim(), Fast()
        runtime = RuaRuntime(
            sim,
            fast,
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(scene="conveyor", reflect_on_done=False),
        )
        await runtime.start()
        old = asyncio.create_task(runtime.switch_command("old goal", wait=True))
        await starting.wait()
        if replace:
            new = asyncio.create_task(runtime.switch_command("new goal", wait=True))
            await new_turn.wait()
        else:
            await runtime.stop_current()
        # Stop/switch must complete before the simulator acknowledges the original request.
        pending.set_result({"running": True})
        assert (await asyncio.shield(old))["status"] == "preempted"
        assert sim.active_future is None and len(fast.prompts_seen) == int(replace)
        if replace:
            assert runtime.status()["current_goal"] == "new goal"
            # The delayed startup must not have overwritten the replacement task handle.
            await runtime.stop_current()
            # The test watchdog itself must never supply the cancellation under test.
            assert (await asyncio.shield(new))["status"] == "preempted"
        assert runtime.status()["current_goal"] is None and runtime.status()["state"] == "idle"
        await runtime.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_reset_scene_clears_fast_and_planner_sessions(tmp_path):
    async def run():
        published = asyncio.Event()

        class Session(_MockRuaLLM):
            async def plan(self, prompt_text, image_paths=None):
                self.turn_num += 1
                return RuaPlan("Check clearance")

            async def stream_fast_action(self, prompt_text, image_paths=None):
                self.turn_num += 1
                await published.wait()
                yield "done"

        fast, planner = Session(), Session()
        runtime = _parallel_runtime(tmp_path, _FakePreemptibleSim(), fast, planner, "primitive")
        runtime.on_event(lambda ev: published.set() if ev.kind == "planner.updated" else None)
        await runtime.start()
        await runtime.switch_command("inspect the work area", wait=True)
        assert fast.turn_num and planner.turn_num and runtime.status()["planner"]["advice"]
        status = await runtime.reset_scene()
        assert fast.turn_num == planner.turn_num == 0
        assert not status["planner"]["advice"] and status["planner"]["updates"] == 0
        await runtime.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("stop", [False, True])
def test_planning_expired_result_is_not_published_or_executed(tmp_path, stop):
    async def run():
        expired = asyncio.Event()

        class Slow(_MockRuaLLM):
            async def plan(self, prompt_text, image_paths):
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    return RuaPlan("old advice", emergency_stop=stop, reason="late stop")

        class Fast(_MockRuaLLM):
            async def stream_fast_action(self, prompt_text, image_paths):
                await expired.wait()
                assert "old advice" not in prompt_text
                yield "done"

        runtime = _parallel_runtime(tmp_path, _FakePreemptibleSim(), Fast(), Slow(), "primitive")
        runtime.cfg.planner_max_age_s = 0.05
        runtime.cfg.planner_interval_s = 1
        runtime.on_event(lambda ev: expired.set() if ev.kind == "planner.expired" else None)
        await runtime.start()
        result = await runtime.switch_command("inspect", wait=True)
        assert result["status"] == "completed"
        state = runtime.status()["planner"]
        assert not state["advice"] and not state["stop_reason"] and not state["updates"]
        await runtime.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_archiving_a_frame_for_two_consumers_keeps_paths_separate(tmp_path):
    source = _FakePreemptibleSim().get_latest_frames()
    archive = RuaHistoryStore(runs_dir=tmp_path)
    fast = archive.save_frame_bundle(source, label="fast")
    slow = archive.save_frame_bundle(source, label="plan")
    assert source.d435_path is None and source.wrist_path is None
    assert fast.d435_path != slow.d435_path and fast.wrist_path != slow.wrist_path


def test_planner_requires_separate_session_and_valid_timing(tmp_path):
    client = _MockRuaLLM()
    with pytest.raises(ValueError, match="independent"):
        RuaRuntime(_FakePreemptibleSim(), client, planner=client)
    for duration in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            RuaRuntimeConfig(planner_interval_s=duration)
        with pytest.raises(ValueError):
            RuaRuntimeConfig(planner_max_age_s=duration)


def test_immediate_stop_before_first_goal_tick_returns_preempted(tmp_path):
    async def run():
        fast = _MockRuaLLM()
        runtime = RuaRuntime(_FakePreemptibleSim(), fast, history=RuaHistoryStore(runs_dir=tmp_path))
        await runtime.start()
        result, _ = await asyncio.gather(runtime.switch_command("inspect", wait=True), runtime.stop_current())
        assert result["status"] == "preempted"
        assert not fast.prompts_seen
        await runtime.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))
