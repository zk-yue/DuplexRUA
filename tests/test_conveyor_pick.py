"""Offline unit tests for the tabletop conveyor-belt RUA dynamic grasping scene."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
import pytest
import requests

from duplex_rua.history import RuaHistoryStore
from duplex_rua.parser import parse_rua_action_line
from duplex_rua.runtime import RuaRuntime, RuaRuntimeConfig
from duplex_rua.server import RuaHttpServer
from duplex_rua.types import CONVEYOR_PRESET_COMMANDS, RuaFrameBundle, RuaReflection
from isaac.control.server import encode_rgb_jpeg
from isaac.rua.camera_calib import PLANE_Z_PRESETS, pixel_to_world_xy, world_to_pixel
from isaac.rua.goals import evaluate_rua_goal, parse_rua_goal
from isaac.tasks.conveyor_pick_spec import (
    BELT_CUBE_CENTER_Z,
    BELT_CUBE_TOP_Z,
    CONVEYOR_CENTER_X,
    CONVEYOR_HEIGHT,
    CONVEYOR_MIN_TCP_Z,
    CONVEYOR_Y_MAX,
    CONVEYOR_Y_MIN,
    DEFAULT_BELT_SPEED,
    DROP_ZONE_CENTER,
    clamp_conveyor_tcp_z,
    compute_belt_slat_y_positions,
    evaluate_conveyor_pick,
    is_cube_missed,
    is_in_drop_zone,
    is_on_belt,
    sample_conveyor_cube_poses,
    validate_belt_speed,
)
from isaac.tasks.rgb_stack_spec import CUBE_COLORS, CUBE_SIZE


def test_conveyor_spec_geometry_and_calibration():
    assert validate_belt_speed(0.03) == pytest.approx(0.03)
    assert validate_belt_speed(-0.05) == pytest.approx(-0.05)
    with pytest.raises(ValueError):
        validate_belt_speed(0.50)
    with pytest.raises(ValueError):
        validate_belt_speed(float("nan"))

    # Belt cube-top plane and drop zone must both project cleanly inside 640x480 D435 frame.
    assert PLANE_Z_PRESETS["belt"] == pytest.approx(CONVEYOR_HEIGHT)
    assert PLANE_Z_PRESETS["belt_mid"] == pytest.approx(BELT_CUBE_CENTER_Z)
    assert PLANE_Z_PRESETS["belt_top"] == pytest.approx(BELT_CUBE_TOP_Z)
    for y in (-0.30, -0.17, -0.04, 0.15, 0.30):
        u, v = world_to_pixel((CONVEYOR_CENTER_X, y, BELT_CUBE_TOP_Z))
        assert 40.0 < u < 600.0 and 100.0 < v < 360.0
        rx, ry = pixel_to_world_xy(u, v, plane_z=BELT_CUBE_TOP_Z)
        assert rx == pytest.approx(CONVEYOR_CENTER_X, abs=1e-4)
        assert ry == pytest.approx(y, abs=1e-4)

    dz_u, dz_v = world_to_pixel((DROP_ZONE_CENTER[0], DROP_ZONE_CENTER[1], 0.0))
    assert 200.0 < dz_u < 440.0 and 330.0 < dz_v < 450.0

    # Conveyor TCP Z safety floor protects belt/rails without restricting drop zone placement.
    assert clamp_conveyor_tcp_z(CONVEYOR_CENTER_X, 0.0, 0.030) == pytest.approx(CONVEYOR_MIN_TCP_Z)
    assert clamp_conveyor_tcp_z(CONVEYOR_CENTER_X, 0.0, 0.080) == pytest.approx(0.080)
    assert clamp_conveyor_tcp_z(DROP_ZONE_CENTER[0], DROP_ZONE_CENTER[1], 0.036) == pytest.approx(0.036)


def test_conveyor_slats_and_pose_sampling():
    ys0 = compute_belt_slat_y_positions(0.0, count=12)
    ys1 = compute_belt_slat_y_positions(0.03, count=12)
    assert len(ys0) == 12
    assert all(CONVEYOR_Y_MIN <= y < CONVEYOR_Y_MAX for y in ys0)
    assert all(CONVEYOR_Y_MIN <= y < CONVEYOR_Y_MAX for y in ys1)
    assert ys1[0] == pytest.approx(ys0[0] + 0.03, abs=1e-6)

    det = sample_conveyor_cube_poses(randomize=False, belt_speed=0.03)
    assert set(det.keys()) == set(CUBE_COLORS)
    for pos, _ in det.values():
        assert is_on_belt(pos)
        assert pos[0] == pytest.approx(CONVEYOR_CENTER_X)
        assert pos[2] == pytest.approx(BELT_CUBE_CENTER_Z + 0.0005, abs=1e-4)

    rng = np.random.default_rng(42)
    rand_poses = sample_conveyor_cube_poses(rng, randomize=True, belt_speed=0.05)
    pts = [np.asarray(rand_poses[c][0][:2]) for c in CUBE_COLORS]
    for i in range(3):
        assert is_on_belt(rand_poses[CUBE_COLORS[i]][0])
        for j in range(i + 1, 3):
            assert float(np.linalg.norm(pts[i] - pts[j])) >= 0.08


def test_conveyor_goal_parsing_and_evaluation():
    g_zh = parse_rua_goal("把传送带上的绿色物块抓取并放到放置区")
    assert g_zh.kind == "conveyor_pick" and g_zh.target_color == "green"

    g_zh_short = parse_rua_goal("抓红块")
    assert g_zh_short.kind == "conveyor_pick" and g_zh_short.target_color == "red"

    g_en = parse_rua_goal("Pick the blue cube from the conveyor and place it in the drop zone")
    assert g_en.kind == "conveyor_pick" and g_en.target_color == "blue"

    # Existing stacking goals must remain unaffected.
    assert parse_rua_goal("把红色放到绿色物块上").kind == "pair_on"
    assert parse_rua_goal("从下到上依次为红、绿、蓝").kind == "stack3"

    id_q = np.array([1.0, 0.0, 0.0, 0.0])
    # 1) On belt
    poses_belt = {
        "red": (np.array([CONVEYOR_CENTER_X, -0.20, BELT_CUBE_CENTER_Z]), id_q),
        "green": (np.array([CONVEYOR_CENTER_X, -0.05, BELT_CUBE_CENTER_Z]), id_q),
        "blue": (np.array([CONVEYOR_CENTER_X, 0.10, BELT_CUBE_CENTER_Z]), id_q),
    }
    ev_belt = evaluate_conveyor_pick(poses_belt, "green", tcp_pos=(0.45, 0.0, 0.25), gripper_gap_m=0.085)
    assert ev_belt.on_belt and not ev_belt.held and not ev_belt.missed and not ev_belt.completed

    # 2) Held mid-air above belt
    poses_held = dict(poses_belt)
    poses_held["green"] = (np.array([CONVEYOR_CENTER_X, 0.02, 0.175]), id_q)
    ev_held = evaluate_conveyor_pick(
        poses_held, "green", tcp_pos=(CONVEYOR_CENTER_X, 0.02, 0.185), gripper_gap_m=0.045
    )
    assert ev_held.held and ev_held.lifted_off_belt and not ev_held.missed and not ev_held.completed

    # 3) Placed and released inside front drop zone -> completed!
    poses_done = dict(poses_belt)
    poses_done["green"] = (np.array([DROP_ZONE_CENTER[0], DROP_ZONE_CENTER[1], CUBE_SIZE * 0.5]), id_q)
    assert is_in_drop_zone(poses_done["green"][0], id_q)
    ev_done = evaluate_rua_goal(
        "把传送带上的绿色物块抓取并放到放置区",
        poses_done,
        tcp_pos=(DROP_ZONE_CENTER[0], DROP_ZONE_CENTER[1], 0.18),
        gripper_gap_m=0.085,
        belt_speed=0.03,
        belt_height=CONVEYOR_HEIGHT,
    )
    assert ev_done.kind == "conveyor_pick" and ev_done.completed is True
    assert ev_done.metrics["in_drop_zone"] is True and ev_done.metrics["missed"] is False

    # 4) Passed off right end of belt -> missed!
    poses_miss = dict(poses_belt)
    poses_miss["green"] = (np.array([CONVEYOR_CENTER_X, CONVEYOR_Y_MAX + 0.06, CUBE_SIZE * 0.5]), id_q)
    assert is_cube_missed(poses_miss["green"][0], belt_speed=0.03)
    ev_miss = evaluate_conveyor_pick(
        poses_miss, "green", tcp_pos=(0.45, 0.0, 0.25), gripper_gap_m=0.085, belt_speed=0.03
    )
    assert ev_miss.missed is True and ev_miss.completed is False

    # Parser must recognize plane=belt_top.
    cmd = parse_rua_action_line("pick_pixel 320 240 plane=belt_top")
    assert cmd is not None and cmd.args["plane_z"] == pytest.approx(BELT_CUBE_TOP_Z)


class _FakeConveyorSim:
    """Offline fake sim with conveyor belt state & non-preempting belt control."""

    def __init__(self):
        self.tcp = [0.45, 0.00, 0.25]
        self.gap_m = 0.085
        self.belt_running = False
        self.belt_speed = DEFAULT_BELT_SPEED
        self.sim_time_s = 0.0
        self.green_pos = np.array([CONVEYOR_CENTER_X, -0.05, BELT_CUBE_CENTER_Z])
        self._seq = 0
        img = np.full((60, 80, 3), 120, dtype=np.uint8)
        self._jpg = encode_rgb_jpeg(img)

    def set_hud(self, header: str, status: str, *, completed: bool = False) -> None:
        pass

    def preempt_motion(self, reason: str = "goal_switched") -> int:
        return 1

    def get_conveyor_state(self) -> dict[str, Any]:
        return {
            "running": self.belt_running,
            "speed_mps": self.belt_speed,
            "belt_height_m": CONVEYOR_HEIGHT,
            "belt_cube_top_z_m": BELT_CUBE_TOP_Z,
            "loop": False,
        }

    def submit_conveyor_control(
        self, *, running: bool | None = None, speed: float | None = None
    ) -> concurrent.futures.Future[dict[str, Any]]:
        if running is not None:
            self.belt_running = bool(running)
        if speed is not None:
            self.belt_speed = validate_belt_speed(speed)
        fut: concurrent.futures.Future[dict[str, Any]] = concurrent.futures.Future()
        fut.set_result({"supported": True, **self.get_conveyor_state()})
        return fut

    def _done_fut(self, cb=None) -> concurrent.futures.Future[dict[str, Any]]:
        fut: concurrent.futures.Future[dict[str, Any]] = concurrent.futures.Future()
        self.sim_time_s += 0.25
        if cb:
            cb()
        fut.set_result({"ok": True, "preempted": False, "reached": True, "steps_taken": 6})
        return fut

    def submit_move_pose(self, x, y, z, **kwargs):
        def _apply():
            self.tcp = [float(x), float(y), float(z)]
            if self.gap_m < 0.06:
                self.green_pos = np.array(
                    [self.tcp[0], self.tcp[1], max(CUBE_SIZE * 0.5, self.tcp[2] - 0.01)]
                )

        return self._done_fut(_apply)

    def submit_goto_pixel(self, u, v, z, **kwargs):
        wx, wy = pixel_to_world_xy(u, v, plane_z=kwargs.get("plane_z", BELT_CUBE_TOP_Z))
        return self.submit_move_pose(wx, wy, z)

    def submit_move_delta(self, dx, dy, dz, **kwargs):
        return self.submit_move_pose(self.tcp[0] + dx, self.tcp[1] + dy, self.tcp[2] + dz)

    def submit_gripper(self, command, *, steps=16):
        def _apply():
            self.gap_m = 0.045 if float(command) > 0 else 0.085
            if self.gap_m >= 0.06 and abs(self.tcp[0] - DROP_ZONE_CENTER[0]) < 0.08:
                self.green_pos = np.array([DROP_ZONE_CENTER[0], DROP_ZONE_CENTER[1], CUBE_SIZE * 0.5])

        return self._done_fut(_apply)

    def submit_go_home(self):
        return self.submit_move_pose(0.45, 0.0, 0.25)

    def submit_reset(self, *, seed=None, randomize_cubes=True, belt_speed=None, belt_running=None):
        if belt_speed is not None:
            self.belt_speed = float(belt_speed)
        if belt_running is not None:
            self.belt_running = bool(belt_running)
        self.green_pos = np.array([CONVEYOR_CENTER_X, -0.05, BELT_CUBE_CENTER_Z])
        self.gap_m = 0.085
        return self._done_fut()

    def get_proprioception(self) -> dict[str, Any]:
        return {
            "eef_pose": {"position": list(self.tcp), "rpy_deg": [0.0, 0.0, 0.0], "yaw_deg": 0.0},
            "gripper": {"gap_m": self.gap_m, "gap_mm": self.gap_m * 1000.0, "command": -1.0},
            "timing": {"sim_time_s": round(self.sim_time_s, 2), "realtime_factor": 1.0, "avg_step_ms": 33.3},
        }

    def get_benchmark_eval(self, goal_text: str) -> dict[str, Any]:
        id_q = np.array([1.0, 0.0, 0.0, 0.0])
        poses = {
            "red": (np.array([CONVEYOR_CENTER_X, -0.25, BELT_CUBE_CENTER_Z]), id_q),
            "green": (self.green_pos.copy(), id_q),
            "blue": (np.array([CONVEYOR_CENTER_X, 0.12, BELT_CUBE_CENTER_Z]), id_q),
        }
        ev = evaluate_rua_goal(
            goal_text,
            poses,
            tcp_pos=self.tcp,
            gripper_gap_m=self.gap_m,
            belt_speed=self.belt_speed,
            belt_height=CONVEYOR_HEIGHT,
        )
        return {
            "held_cube": "green" if self.gap_m < 0.06 else None,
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
            seq=self._seq,
            sim_time_s=self.sim_time_s,
            proprio=self.get_proprioception(),
        )

    def request_fresh_frames(self, timeout_s: float = 0.8) -> RuaFrameBundle:
        return self.get_latest_frames()


class _FakeConveyorDeltaLLM:
    model = "fake-deepseek-flash"

    def __init__(self):
        self.last_ttft_ms = 120.0
        self.step = 0
        self._script = [
            "move_delta -0.03 -0.05 -0.18 0 0 0\n",
            "grip grasp\n",
            "move_delta 0.0 0.0 0.11 0 0 0\n",
            "move_delta 0.18 0.05 -0.14 0 0 0\n",
            "grip open\n",
            "move_delta 0.0 0.0 0.14 0 0 0\n",
            'done "已将绿色物块放入放置区"\n',
        ]

    async def start(self) -> None:
        pass

    async def reset_thread(self) -> None:
        self.step = 0

    async def interrupt_active_turn(self) -> None:
        pass

    async def aclose(self) -> None:
        pass

    async def stream_fast_action(self, prompt: str, image_paths: list[str]) -> AsyncIterator[str]:
        idx = min(self.step, len(self._script) - 1)
        self.step += 1
        yield self._script[idx]

    async def reflect_low_thinking(self, prompt: str, image_paths: list[str]) -> RuaReflection:
        return RuaReflection(
            task_completed=True,
            should_continue=False,
            next_action_plan="",
            reason="Green cube rests inside green-bordered drop zone.",
            elapsed_ms=210.0,
        )


def test_rua_conveyor_runtime_and_http_api(tmp_path):
    sim = _FakeConveyorSim()
    llm = _FakeConveyorDeltaLLM()
    rt = RuaRuntime(
        sim,
        llm,
        history=RuaHistoryStore(runs_dir=tmp_path),
        cfg=RuaRuntimeConfig(
            scene="conveyor",
            control_mode="delta",
            max_steps_per_goal=20,
            delta_min_period_s=0.01,
        ),
    )

    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run_loop():
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    t = threading.Thread(target=_run_loop, daemon=True)
    t.start()
    ready.wait()
    asyncio.run_coroutine_threadsafe(rt.start(), loop).result(timeout=5.0)
    server = RuaHttpServer(rt, loop, host="127.0.0.1", port=0)
    server.start()
    base = f"http://127.0.0.1:{server.bound_port}"

    try:
        # Status reports conveyor scene + conveyor presets + belt armed (paused).
        st = requests.get(f"{base}/api/state", timeout=5.0).json()
        assert st["scene"] == "conveyor"
        assert st["conveyor"]["running"] is False
        assert st["conveyor"]["speed_mps"] == pytest.approx(0.03)
        assert st["presets"] == list(CONVEYOR_PRESET_COMMANDS)

        # Conveyor control API updates speed without error.
        c_res = requests.post(
            f"{base}/api/rua/conveyor", json={"speed": 0.05, "running": False}, timeout=5.0
        ).json()
        assert c_res["speed_mps"] == pytest.approx(0.05)
        assert c_res["running"] is False

        # Running conveyor demo auto-starts the belt and records real-time metrics.
        rep = asyncio.run_coroutine_threadsafe(rt.run_conveyor_demo(target_color="green"), loop).result(
            timeout=15.0
        )
        assert sim.belt_running is True
        assert rep["result"]["status"] == "completed"
        assert rep["benchmark"]["goal_eval"]["completed"] is True
        rm = rep["realtime_metrics"]
        assert rm["belt_speed_mps"] == pytest.approx(0.05)
        assert rm["first_action_latency_ms"] is not None and rm["first_action_latency_ms"] >= 0.0
        assert rm["time_to_grasp_s"] is not None
        assert rm["time_to_complete_s"] is not None
        assert rm["target_missed"] is False
        assert rm["avg_vlm_ttft_ms"] == pytest.approx(120.0)
    finally:
        server.stop()
        loop.call_soon_threadsafe(loop.stop)
        t.join(timeout=3.0)
