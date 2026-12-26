"""Offline unit tests for the DuplexRUA runtime and the Isaac reference adapter."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
import requests

from duplex_rua.deepseek_client import DeepSeekRuaClient, DeepSeekRuaConfig, load_dotenv_file
from duplex_rua.history import RuaHistoryStore
from duplex_rua.parser import RuaLineParser, parse_rua_action_line
from duplex_rua.reflection import parse_reflection_json
from duplex_rua.runtime import RuaRuntime, RuaRuntimeConfig
from duplex_rua.server import RuaHttpServer
from duplex_rua.types import RuaFrameBundle, RuaReflection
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


def test_delta_uses_frame_pose_and_skips_grip_after_timeout(tmp_path):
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
            assert "pos=(0.4100, 0.0000, 0.2000)" in prompt_text
            self.turn_num += 1
            yield ["move_delta 0.10 0 0\n", "grip grasp\n", "grip grasp\n", "done\n"][self.turn_num - 1]

    async def run():
        sim = BlockedSim()
        sim.tcp = [0.45, 0.04, 0.23]
        runtime = RuaRuntime(
            sim,
            Commands(),
            history=RuaHistoryStore(runs_dir=tmp_path),
            cfg=RuaRuntimeConfig(control_mode="delta", delta_min_period_s=0.001, max_steps_per_goal=4),
        )
        await runtime.start()
        result = await runtime.switch_command("pick", wait=True)
        assert result["status"] == "max_steps" and result["steps"] == 4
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
            yield "wait 1000\n" if "ACTIVE USER GOAL (scenario_initial)" in prompt_text else "done\n"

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
