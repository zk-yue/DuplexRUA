"""Offline unit tests for the EEF-pose control API, HTTP server and LLM agent."""

import json
import re
import threading
import time
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import requests

from isaac.control.llm_agent import LlmAgentConfig, LlmStackAgent
from isaac.control.protocol import (
    EEF_WORKSPACE_LIMITS,
    EefPoseClient,
    clamp_eef_position,
    get_gemini_tool_declarations,
    get_openai_tool_schemas,
    resolve_gripper_command,
)
from isaac.control.server import EefControlServer
from isaac.tasks.video_recorder import AsyncDualViewRecorder


def test_clamp_eef_position_and_gripper_presets():
    assert clamp_eef_position((0.45, 0.0, 0.15)) == (0.45, 0.0, 0.15)
    assert clamp_eef_position((0.0, -1.0, -0.5)) == (
        EEF_WORKSPACE_LIMITS["x"][0],
        EEF_WORKSPACE_LIMITS["y"][0],
        EEF_WORKSPACE_LIMITS["z"][0],
    )
    assert clamp_eef_position((1.5, 2.0, 1.0)) == (
        EEF_WORKSPACE_LIMITS["x"][1],
        EEF_WORKSPACE_LIMITS["y"][1],
        EEF_WORKSPACE_LIMITS["z"][1],
    )
    assert resolve_gripper_command("open") == -1.0
    assert resolve_gripper_command("grasp") == 0.12
    assert resolve_gripper_command("close") == 0.60
    assert resolve_gripper_command("0.25") == 0.25
    assert resolve_gripper_command(5.0) == 1.0
    assert resolve_gripper_command(-3.0) == -1.0
    with pytest.raises(ValueError):
        resolve_gripper_command("invalid")


def test_tool_schemas_openai_and_gemini():
    openai_tools = get_openai_tool_schemas()
    gemini_tools = get_gemini_tool_declarations()
    names = {t["function"]["name"] for t in openai_tools}
    assert names == {"get_state", "move_eef_pose", "set_gripper", "go_home", "wait_steps"}
    assert {t["name"] for t in gemini_tools} == names


class _FakeEefController:
    """Deterministic fake EEF controller for offline HTTP and LLM loop tests."""

    def __init__(self):
        self.pos = [0.45, 0.20, 0.25]
        self.yaw_deg = 0.0
        self.gripper_cmd = -1.0
        self.steps = 0
        self.instruction = "从下到上依次为红、绿、蓝"
        self.completed = False

    def get_state(self):
        return {
            "eef_pose": {
                "position": list(self.pos),
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "yaw_rad": 0.0,
                "yaw_deg": self.yaw_deg,
            },
            "gripper": {
                "gap_m": 0.085 if self.gripper_cmd < 0 else 0.045,
                "command": self.gripper_cmd,
                "is_open": self.gripper_cmd < 0,
            },
            "timing": {
                "step_dt_ms": 33.33,
                "last_step_ms": 33.33,
                "avg_step_ms": 33.33,
                "realtime_factor": 1.0,
                "realtime_sync": True,
            },
            "task": {
                "instruction": self.instruction,
                "target_order": ["red", "green", "blue"],
                "stage1_stacked": self.completed,
                "stage2_stacked": self.completed,
                "all_stacked": self.completed,
                "released": True,
                "success": self.completed,
                "held_steps": 10 if self.completed else 0,
                "success_hold_steps": 8,
                "task_completed": self.completed,
                "reward": 8.5 if self.completed else 0.5,
                "xy_errors_m": [0.0, 0.0],
                "z_errors_m": [0.0, 0.0],
                "tilt_deg": {"red": 0.0, "green": 0.0, "blue": 0.0},
                "cube_poses": {
                    "red": {"pos": [0.48, -0.10, 0.024], "yaw_mod90_deg": 0.0},
                    "green": {"pos": [0.48, 0.02, 0.024], "yaw_mod90_deg": 5.0},
                    "blue": {"pos": [0.48, 0.14, 0.024], "yaw_mod90_deg": -5.0},
                },
            },
            "step_count": self.steps,
        }

    def capture_cameras_jpeg(self):
        return {"d435": b"\xff\xd8\xff\xd9", "wrist": b"\xff\xd8\xff\xd9"}

    def move_eef_pose(self, x, y, z, yaw_deg=None, quat_wxyz=None, gripper=None, **_kwargs):
        self.pos = list(clamp_eef_position((x, y, z)))
        if yaw_deg is not None:
            self.yaw_deg = float(yaw_deg)
        if gripper is not None:
            self.gripper_cmd = resolve_gripper_command(gripper)
        self.steps += 10
        return {"reached": True, "steps_taken": 10, "pos_error_m": 0.001, "state": self.get_state()}

    def move_eef_delta(self, dx=0.0, dy=0.0, dz=0.0, dyaw_deg=0.0, gripper=None):
        return self.move_eef_pose(
            self.pos[0] + dx,
            self.pos[1] + dy,
            self.pos[2] + dz,
            yaw_deg=self.yaw_deg + dyaw_deg,
            gripper=gripper,
        )

    def set_gripper(self, command, steps=18):
        self.gripper_cmd = resolve_gripper_command(command)
        self.steps += steps
        return {"gripper_cmd": self.gripper_cmd, "state": self.get_state()}

    def go_home(self):
        return self.move_eef_pose(0.45, 0.20, 0.25, yaw_deg=0.0, gripper="open")

    def wait_steps(self, steps=12):
        self.steps += steps
        self.completed = True
        return {"steps_held": steps, "state": self.get_state()}

    def reset_scene(self, instruction=None, order=None, seed=None, randomize_cubes=None):
        if instruction:
            self.instruction = instruction
        self.completed = False
        self.pos = [0.45, 0.20, 0.25]
        return self.get_state()

    def dispatch_tool(self, name, arguments=None):
        args = dict(arguments or {})
        if name == "get_state":
            return self.get_state()
        if name == "move_eef_pose":
            return self.move_eef_pose(**args)
        if name == "set_gripper":
            return self.set_gripper(**args)
        if name == "go_home":
            return self.go_home()
        if name == "wait_steps":
            return self.wait_steps(**args)
        raise ValueError(name)


def test_http_server_and_client_roundtrip():
    ctrl = _FakeEefController()
    server = EefControlServer(ctrl, host="127.0.0.1", port=0)
    server.start()
    stop_pump = threading.Event()

    def _pump():
        while not stop_pump.is_set():
            server.process_one_pending(timeout=0.01)

    pump_thread = threading.Thread(target=_pump, daemon=True)
    pump_thread.start()
    try:
        base = f"http://127.0.0.1:{server.bound_port}"
        client = EefPoseClient(base)
        sess = requests.Session()
        sess.trust_env = False

        # Verify interactive Web UI and camera JPEG endpoints.
        ui = sess.get(f"{base}/")
        assert ui.status_code == 200 and "Move to EEF Pose" in ui.text and "Run LLM Agent" in ui.text
        assert "DuplexRUA" in ui.text
        assert set(re.findall(r"/api/camera/(\w+)\.jpg", ui.text)) == {"d435", "wrist"}
        for camera in ("d435", "wrist"):
            assert client.get_camera_jpeg(camera).startswith(b"\xff\xd8")

        # Exercise EEF pose, delta jog, gripper, reset, and hold endpoints.
        res = client.move_eef_pose(0.50, 0.05, 0.12, yaw_deg=15.0)
        assert res["reached"] and res["state"]["eef_pose"]["position"] == [0.50, 0.05, 0.12]

        res_jog = client.move_eef_delta(dx=0.02, dz=-0.02)
        assert res_jog["state"]["eef_pose"]["position"] == pytest.approx([0.52, 0.05, 0.10])

        res_grip = client.set_gripper("grasp")
        assert res_grip["gripper_cmd"] == 0.12

        res_wait = client.wait_steps(12)
        assert res_wait["state"]["task"]["task_completed"] is True

        res_reset = client.reset_scene(instruction="从下到上依次为蓝、红、绿")
        assert res_reset["task"]["instruction"] == "从下到上依次为蓝、红、绿"
        assert res_reset["task"]["task_completed"] is False
    finally:
        stop_pump.set()
        pump_thread.join(timeout=2.0)
        server.stop()


def test_llm_agent_openai_and_gemini_tool_loops():
    def _mock_resp(payload):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = payload
        return resp

    # OpenAI multi-turn tool-calling sequence.
    ctrl = _FakeEefController()
    openai_session = MagicMock()
    openai_session.post.side_effect = [
        _mock_resp(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Inspecting scene.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "get_state", "arguments": "{}"},
                                }
                            ],
                        }
                    }
                ]
            }
        ),
        _mock_resp(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Moving and settling.",
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "move_eef_pose",
                                        "arguments": json.dumps({"x": 0.48, "y": -0.10, "z": 0.15}),
                                    },
                                },
                                {
                                    "id": "call_3",
                                    "type": "function",
                                    "function": {
                                        "name": "wait_steps",
                                        "arguments": json.dumps({"steps": 12}),
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        ),
    ]
    agent_oai = LlmStackAgent(
        ctrl,
        LlmAgentConfig(provider="openai", model="gpt-4o-mini", api_key="test-key"),
        session=openai_session,
    )
    res_oai = agent_oai.run()
    assert res_oai.success is True
    assert res_oai.tool_calls == 3

    # Gemini multi-turn tool-calling sequence.
    ctrl2 = _FakeEefController()
    gemini_session = MagicMock()
    gemini_session.post.side_effect = [
        _mock_resp(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"functionCall": {"name": "get_state", "args": {}}}],
                        }
                    }
                ]
            }
        ),
        _mock_resp(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "move_eef_pose",
                                        "args": {"x": 0.48, "y": 0.0, "z": 0.14},
                                    }
                                },
                                {"functionCall": {"name": "wait_steps", "args": {"steps": 12}}},
                            ],
                        }
                    }
                ]
            }
        ),
    ]
    agent_gem = LlmStackAgent(
        ctrl2,
        LlmAgentConfig(provider="gemini", model="gemini-2.5-flash", api_key="test-key"),
        session=gemini_session,
    )
    res_gem = agent_gem.run()
    assert res_gem.success is True
    assert res_gem.tool_calls == 3
    for call in gemini_session.post.call_args_list:
        assert "test-key" not in call.args[0]
        assert "params" not in call.kwargs
        assert call.kwargs["headers"]["x-goog-api-key"] == "test-key"
        assert call.kwargs["allow_redirects"] is False


@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize(
    ("base_url", "client_key", "expected_key"),
    [
        ("", "", "server-key"),
        ("https://custom.example/v1", "", ""),
        ("https://custom.example/v1", "client-key", "client-key"),
        ("http://localhost:8000/v1", "", ""),
    ],
)
def test_web_llm_credentials(monkeypatch, provider, base_url, client_key, expected_key):
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "LLM_API_KEY"):
        monkeypatch.setenv(name, "server-key")
    # The CLI explicitly selects its own destination and can still use environment keys.
    assert LlmAgentConfig(provider=provider, base_url=base_url).resolved().api_key == "server-key"

    started = threading.Event()
    agents = []

    def capture_agent(agent, user_prompt=None):
        agents.append(agent)
        started.set()
        return MagicMock(success=True)

    monkeypatch.setattr(LlmStackAgent, "run", capture_agent)
    server = EefControlServer(_FakeEefController())
    server.start_llm_background(
        {"provider": provider, "base_url": base_url, "api_key": client_key, "allow_env_credentials": True}
    )
    assert started.wait(timeout=2)
    agent = agents[0]
    assert agent.config.api_key == expected_key
    if base_url:
        assert agent.config.base_url == base_url
        assert not agent._session.trust_env


@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize("failure", ["timeout", "exception"])
def test_llm_batch_skips_gripper_after_failed_motion(provider, failure):
    ctrl = _FakeEefController()
    ctrl.gripper_cmd = 0.12
    ctrl.move_eef_pose = MagicMock(return_value={"reached": False, "state": ctrl.get_state()})
    if failure == "exception":
        ctrl.move_eef_pose.side_effect = ValueError("invalid pose")
    agent = LlmStackAgent(ctrl, LlmAgentConfig(provider=provider, api_key="test-key", max_turns=1))
    calls = [
        {"name": "move_eef_pose", "args": {"x": 0.6, "y": 0, "z": 0.1}},
        {"name": "get_state", "args": {}},
        {"name": "set_gripper", "args": {"command": "open"}},
    ]
    if provider == "openai":
        tools = [
            {"id": str(i), "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
            for i, c in enumerate(calls)
        ]
        agent._call_openai = MagicMock(return_value={"choices": [{"message": {"tool_calls": tools}}]})
    else:
        parts = [{"functionCall": c} for c in calls]
        agent._call_gemini = MagicMock(return_value={"candidates": [{"content": {"parts": parts}}]})
    result = agent.run()
    assert not result.success
    ctrl.move_eef_pose.assert_called_once()
    assert ctrl.gripper_cmd == 0.12
    responses = [e["result"] for e in result.trace if e["type"] == "tool_result"]
    assert len(responses) == 3
    assert "eef_pose" in responses[1]
    assert "Skipped" in responses[2]["error"]


def test_server_async_jpeg_encoder_roundtrip():
    class _RgbController(_FakeEefController):
        def __init__(self):
            super().__init__()
            self.frame_val = 40

        def capture_cameras_rgb(self):
            self.frame_val = (self.frame_val + 30) % 255
            d435 = np.full((60, 80, 3), self.frame_val, dtype=np.uint8)
            wrist = np.full((60, 80, 3), 255 - self.frame_val, dtype=np.uint8)
            return {"d435": d435, "wrist": wrist}

    ctrl = _RgbController()
    server = EefControlServer(ctrl, host="127.0.0.1", port=0)
    server.start()
    try:
        base = f"http://127.0.0.1:{server.bound_port}"
        client = EefPoseClient(base)
        jpg_d435 = client.get_camera_jpeg("d435")
        jpg_wrist = client.get_camera_jpeg("wrist")
        assert jpg_d435.startswith(b"\xff\xd8")
        assert jpg_wrist.startswith(b"\xff\xd8")
        img = cv2.imdecode(np.frombuffer(jpg_d435, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (60, 80, 3)

        # Non-blocking refresh should return quickly and update frames on the worker thread.
        t0 = time.perf_counter()
        for _ in range(5):
            server.refresh_cache(blocking=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 250.0
        server.refresh_cache(blocking=True)
        jpg_after = client.get_camera_jpeg("d435")
        assert jpg_after.startswith(b"\xff\xd8")
        assert jpg_after != jpg_d435
    finally:
        server.stop()


def test_async_dual_view_recorder_writes_all_frames(tmp_path):
    video_path = tmp_path / "async_test.mp4"
    recorder = AsyncDualViewRecorder(video_path, fps=30.0, panel_size=(320, 240))
    for i in range(12):
        d435 = np.full((240, 320, 3), (i * 20) % 255, dtype=np.uint8)
        wrist = np.full((240, 320, 3), (255 - i * 20) % 255, dtype=np.uint8)
        recorder.submit_arrays(
            d435,
            wrist,
            step_idx=i,
            sim_t=i / 30.0,
            order_str="RED -> GREEN -> BLUE",
            status="COMPLETED" if i == 11 else "RUNNING",
            completed=(i == 11),
        )
    recorder.close()
    assert recorder.frames == 12
    assert recorder.written_frames == 12
    assert video_path.exists() and video_path.stat().st_size > 0

    cap = cv2.VideoCapture(str(video_path))
    try:
        read_count = 0
        shape = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            shape = frame.shape
            read_count += 1
        assert read_count == 12
        assert shape == (240 + 44, 640, 3)
    finally:
        cap.release()
