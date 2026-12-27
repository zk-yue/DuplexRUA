"""Continuous 1:1 realtime (30 Hz) preemptible UR5 simulation driver for RUA.

Unlike request-blocking controllers, ``RealtimeUr5Sim`` advances PhysX + dual
640x480 quality cameras continuously on the main thread at a target of 30 Hz
even while the LLM is thinking or idle. A stop or goal switch holds the measured
pose and preserves the gripper command at the next control tick.
"""

from __future__ import annotations

import concurrent.futures
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from isaaclab.utils.math import compute_pose_error, quat_mul
from scipy.spatial.transform import Rotation

from duplex_rua.types import RuaFrameBundle
from isaac.control.protocol import clamp_eef_position, normalize_quat_wxyz, resolve_gripper_command
from isaac.control.server import encode_rgb_jpeg
from isaac.tasks.conveyor_pick_spec import CONVEYOR_LENGTH_Y, clamp_conveyor_tcp_z
from isaac.tasks.rgb_stack_spec import CUBE_SIZE, TASK_HOME_TCP
from isaac.workcell.geometry import CAMERA_CLIP, POSITION_STEP_M, ROTATION_STEP_RAD

from .camera_calib import (
    annotate_d435_for_vlm,
    annotate_wrist_for_vlm,
    pixel_to_world_xy,
    world_to_pixel,
    wrist_shadow_pixel,
)
from .goals import detect_held_cube, evaluate_rua_goal
from .spatial import FrontCamera
from .spatial_frame import FrontSpatialFrame

if TYPE_CHECKING:
    from isaac.tasks.rgb_stack import RgbStackEnv
    from isaac.tasks.video_recorder import AsyncDualViewRecorder

_MIN_PASS_SPEED = 1e-6


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _quat_to_rot(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _same_pose(expected: tuple, actual: tuple) -> bool:
    """Accept sub-0.1 mm and ~0.1 degree solver noise, including opposite quaternion signs."""
    pos, quat = expected
    other_pos, other_quat = actual
    return (
        math.dist(pos, other_pos) <= 0.0001
        and min(np.linalg.norm(quat - other_quat), np.linalg.norm(quat + other_quat)) <= 0.001
    )


@dataclass
class _MotionRequest:
    kind: str  # "move" | "gripper" | "home" | "reset" | "conveyor_pass"
    params: dict[str, Any]
    future: concurrent.futures.Future[dict[str, Any]] = field(default_factory=concurrent.futures.Future)
    steps_taken: int = 0

    def finish(self, **result: Any) -> None:
        # An asyncio caller may have cancelled its wrapped future during this tick.
        try:
            self.future.set_result({"steps_taken": self.steps_taken, **result})
        except concurrent.futures.InvalidStateError:
            if not self.future.cancelled():
                raise


class RealtimeUr5Sim:
    """Continuous 30 Hz 1:1 realtime UR5 simulator with tick-level motion preemption."""

    def __init__(
        self,
        env: RgbStackEnv,
        *,
        recorder: AsyncDualViewRecorder | None = None,
        ui_capture_every: int = 2,
        spatial_mode: str = "rgb",
    ):
        if not env.cfg.realtime:
            raise ValueError("RealtimeUr5Sim requires realtime=True")
        if spatial_mode not in ("rgb", "depth", "cloud"):
            raise ValueError("Expected spatial_mode rgb, depth or cloud")
        self.spatial_mode = spatial_mode
        self._front_camera: FrontCamera | None = None
        self.env = env
        self.recorder = recorder
        self._ui_capture_every = max(1, int(ui_capture_every))

        self._lock = threading.Lock()
        self._motion_epoch: int = 0
        self._pending_req: _MotionRequest | None = None
        self._active_req: _MotionRequest | None = None
        self._pending_conveyor_cmds: list[
            tuple[dict[str, Any], concurrent.futures.Future[dict[str, Any]]]
        ] = []
        self._preempt_reason: str | None = None
        self._stop_event = threading.Event()

        # Simulation state (owned by main thread, snapshots published under _state_lock).
        self._home_q: torch.Tensor | None = None
        self._home_rot_inv: np.ndarray | None = None
        self._hold_pos: torch.Tensor | None = None
        self._hold_q: torch.Tensor | None = None
        # Full 6-DoF commanded orientation target (updated by any roll/pitch/yaw or quat cmd).
        self._target_q: torch.Tensor | None = None
        self._gripper_cmd: float = -1.0
        self._step_count: int = 0
        self._sim_time_s: float = 0.0
        self._recent_step_ms: list[float] = []
        self._last_tick_end: float | None = None
        self._last_target_uv: tuple[float, float] | None = None
        # Private to the physics thread. Replay never exposes the layout to either agent.
        self._opening_layout: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        self._preview_speed: float | None = None
        self._preview_end_tick: int = 0

        # Active motion progress fields (main thread only).
        self._move_target_pos: torch.Tensor | None = None
        self._move_target_q: torch.Tensor | None = None
        self._move_steps: int = 0
        self._move_max_steps: int = 160
        self._move_pos_tol: float = 0.004
        self._move_rot_tol: float = 0.05
        self._move_speed_scale: float = 1.0
        self._grip_start_cmd: float = -1.0
        self._grip_target_cmd: float = -1.0
        self._grip_step: int = 0
        self._grip_total_steps: int = 16
        self._grip_hold_tail: int = 6
        self._home_phase: int = 0

        # HUD header & rich telemetry overlay for optional video recording.
        self._hud_header: str = "DuplexRUA (1:1 Realtime)"
        self._hud_status: str = "IDLE"
        self._hud_completed: bool = False
        self._hud_overlay: dict[str, Any] | None = None

        # Published thread-safe snapshots for HTTP / RUA runtime.
        self._state_lock = threading.Lock()
        self._cached_proprio: dict[str, Any] = {}
        self._cached_cubes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._cached_conveyor: dict[str, Any] | None = None
        self._pass_available = False
        self._cached_bundle: RuaFrameBundle | None = None
        self._frame_cond = threading.Condition()
        self._frame_seq: int = 0
        self._frame_generation = 0
        self._fresh_capture_requested: bool = False

        # Background pinned-memory JPEG encoder (zero GPU stall on main thread).
        self._pinned_pool: queue.Queue[tuple[torch.Tensor, ...]] | None = None
        self._pinned_shapes: tuple[tuple[int, ...], ...] | None = None
        self._encode_error: Exception | None = None
        self._encode_cond = threading.Condition()
        self._encode_job: tuple | None = None
        self._encode_thread = threading.Thread(
            target=self._jpeg_encoder_loop, name="rua-jpeg-encoder", daemon=True
        )
        self._encode_thread.start()

    # ------------------------------------------------------------------ HUD / public controls
    @property
    def is_conveyor(self) -> bool:
        return hasattr(self.env, "get_conveyor_state")

    def get_conveyor_state(self) -> dict[str, Any] | None:
        with self._state_lock:
            return dict(self._cached_conveyor) if self._cached_conveyor is not None else None

    # Fixed camera geometry only. The runtime supplies its own reference points.
    project_front = staticmethod(world_to_pixel)
    unproject_front = staticmethod(pixel_to_world_xy)

    def can_replay_observation(self) -> bool:
        """An armed, stopped belt can run a pass in either direction at nonzero speed."""
        with self._state_lock:
            return self._pass_available

    def _cache_conveyor_locked(self, state: dict[str, Any] | None) -> None:
        # Only the physics thread reads the unrounded speed. The runtime gets a boolean.
        self._cached_conveyor = state
        self._pass_available = (
            state is not None and abs(getattr(self.env, "belt_speed", 0.0)) > _MIN_PASS_SPEED
        )

    def submit_conveyor_control(
        self,
        *,
        running: bool | None = None,
        speed: float | None = None,
    ) -> concurrent.futures.Future[dict[str, Any]]:
        """Update conveyor belt running state or speed on the next tick without preempting arm motion."""
        fut: concurrent.futures.Future[dict[str, Any]] = concurrent.futures.Future()
        if not self.is_conveyor:
            fut.set_result({"supported": False})
            return fut
        cmd: dict[str, Any] = {}
        if running is not None:
            cmd["running"] = bool(running)
        if speed is not None:
            cmd["speed"] = _finite(speed, "speed")
        with self._lock:
            self._pending_conveyor_cmds.append((cmd, fut))
        return fut

    def submit_observation_pass(self, phase: str) -> concurrent.futures.Future[dict[str, Any]]:
        """Rewind one experiment on the simulation thread without resetting the runtime goal."""
        if not self.is_conveyor or phase not in ("observe", "pause", "execute"):
            raise ValueError("Expected a conveyor pass phase: observe, pause or execute")
        return self._submit("conveyor_pass", {"phase": phase})

    submit_conveyor_pass = submit_observation_pass

    def set_hud(self, header: str, status: str, *, completed: bool = False) -> None:
        with self._state_lock:
            self._hud_header = header[:72]
            self._hud_status = status[:24]
            self._hud_completed = completed

    def set_hud_overlay(self, overlay: dict[str, Any] | None) -> None:
        with self._state_lock:
            self._hud_overlay = dict(overlay) if overlay is not None else None

    def _next_epoch_locked(self) -> int:
        self._motion_epoch += 1
        return self._motion_epoch

    def preempt_motion(self, reason: str = "goal_switched") -> int:
        """Preempt active or queued robot motion on the next control tick.

        Preserves the current gripper command so a grasped cube stays securely held.
        """
        with self._lock:
            epoch = self._next_epoch_locked()
            pending = self._pending_req
            self._pending_req = None
            self._preempt_reason = reason
            self._fresh_capture_requested = True
        if pending is not None:
            pending.finish(ok=True, preempted=True, reached=False, reason=reason)
        return epoch

    def _submit(self, kind: str, params: dict[str, Any]) -> concurrent.futures.Future[dict[str, Any]]:
        with self._lock:
            self._next_epoch_locked()
            pending = self._pending_req
            req = _MotionRequest(kind=kind, params=params)
            self._pending_req = req
        if pending is not None:
            pending.finish(ok=True, preempted=True, reached=False, reason="superseded")
        return req.future

    def submit_move_pose(
        self,
        x: float,
        y: float,
        z: float,
        *,
        roll_deg: float | None = None,
        pitch_deg: float | None = None,
        yaw_deg: float | None = None,
        droll_deg: float = 0.0,
        dpitch_deg: float = 0.0,
        dyaw_deg: float = 0.0,
        quat_wxyz: tuple[float, float, float, float] | list[float] | None = None,
        gripper: float | str | None = None,
        max_steps: int = 160,
        pos_tol: float = 0.004,
        speed_scale: float = 1.0,
    ) -> concurrent.futures.Future[dict[str, Any]]:
        cx, cy, cz = clamp_eef_position((x, y, z))
        if self.is_conveyor:
            belt_h = float(getattr(self.env.cfg, "belt_height", 0.036))
            cz = clamp_conveyor_tcp_z(cx, cy, cz, belt_height=belt_h)
        pos_tol = _finite(pos_tol, "pos_tol")
        speed_scale = _finite(speed_scale, "speed_scale")
        if pos_tol <= 0.0 or speed_scale <= 0.0:
            raise ValueError("pos_tol and speed_scale must be positive")

        def angle(degrees: float) -> float:
            return math.remainder(_finite(degrees, "angle"), 360.0)

        params: dict[str, Any] = {
            "x": cx,
            "y": cy,
            "z": cz,
            "roll_deg": angle(roll_deg) if roll_deg is not None else None,
            "pitch_deg": angle(pitch_deg) if pitch_deg is not None else None,
            "yaw_deg": angle(yaw_deg) if yaw_deg is not None else None,
            "droll_deg": angle(droll_deg),
            "dpitch_deg": angle(dpitch_deg),
            "dyaw_deg": angle(dyaw_deg),
            "quat_wxyz": normalize_quat_wxyz(quat_wxyz) if quat_wxyz is not None else None,
            "gripper": resolve_gripper_command(gripper) if gripper is not None else None,
            "max_steps": max(1, min(int(_finite(max_steps, "max_steps")), 240)),
            "pos_tol": pos_tol,
            "speed_scale": max(0.15, min(speed_scale, 1.0)),
        }
        return self._submit("move", params)

    def submit_goto_pixel(
        self,
        u: float,
        v: float,
        z: float,
        *,
        plane_z: float = CUBE_SIZE,
        yaw_deg: float | None = None,
        gripper: float | str | None = None,
        max_steps: int = 160,
    ) -> concurrent.futures.Future[dict[str, Any]]:
        wx, wy = pixel_to_world_xy(_finite(u, "u"), _finite(v, "v"), plane_z=plane_z)
        with self._state_lock:
            self._last_target_uv = (float(u), float(v))
        return self.submit_move_pose(wx, wy, z, yaw_deg=yaw_deg, gripper=gripper, max_steps=max_steps)

    def submit_move_delta(
        self,
        dx: float,
        dy: float,
        dz: float,
        *,
        droll_deg: float = 0.0,
        dpitch_deg: float = 0.0,
        dyaw_deg: float = 0.0,
        gripper: float | str | None = None,
        max_steps: int = 80,
        speed_scale: float = 1.0,
    ) -> concurrent.futures.Future[dict[str, Any]]:
        proprio = self.get_proprioception()
        px, py, pz = proprio["eef_pose"]["position"]
        return self.submit_move_pose(
            px + float(dx),
            py + float(dy),
            pz + float(dz),
            droll_deg=float(droll_deg),
            dpitch_deg=float(dpitch_deg),
            dyaw_deg=float(dyaw_deg),
            gripper=gripper,
            max_steps=max_steps,
            speed_scale=speed_scale,
        )

    def submit_gripper(
        self, command: float | str, *, steps: int = 16
    ) -> concurrent.futures.Future[dict[str, Any]]:
        return self._submit(
            "gripper",
            {
                "command": resolve_gripper_command(command),
                "steps": max(4, min(int(_finite(steps, "steps")), 48)),
            },
        )

    def submit_go_home(self) -> concurrent.futures.Future[dict[str, Any]]:
        with self._state_lock:
            self._last_target_uv = None
        return self._submit("home", {})

    def submit_reset(
        self,
        *,
        seed: int | None = None,
        randomize_cubes: bool = True,
        belt_speed: float | None = None,
        belt_running: bool | None = None,
    ) -> concurrent.futures.Future[dict[str, Any]]:
        with self._state_lock:
            self._last_target_uv = None
        params: dict[str, Any] = {"seed": seed, "randomize_cubes": bool(randomize_cubes)}
        if belt_speed is not None:
            params["belt_speed"] = _finite(belt_speed, "belt_speed")
        if belt_running is not None:
            params["belt_running"] = bool(belt_running)
        return self._submit("reset", params)

    # ------------------------------------------------------------------ Snapshots (thread-safe)
    def get_proprioception(self) -> dict[str, Any]:
        """Return ONLY real-world deployable robot proprioception (zero cube coordinates)."""
        with self._state_lock:
            return dict(self._cached_proprio)

    def get_benchmark_eval(self, goal_text: str) -> dict[str, Any]:
        """Oracle benchmark evaluation & held-cube detection (dashboard/tests only, NEVER sent to LLM)."""
        with self._state_lock:
            cubes = {k: (v[0].copy(), v[1].copy()) for k, v in self._cached_cubes.items()}
            proprio = dict(self._cached_proprio)
            conveyor = dict(self._cached_conveyor) if self._cached_conveyor is not None else None
        if not cubes or not proprio:
            return {"goal_eval": None, "held_cube": None}
        tcp = proprio["eef_pose"]["position"]
        gap_m = proprio["gripper"]["gap_m"]
        extra_kw: dict[str, Any] = {}
        if conveyor is not None:
            extra_kw["belt_speed"] = float(conveyor.get("speed_mps", 0.03))
            extra_kw["belt_height"] = float(conveyor.get("belt_height_m", 0.036))
        ev = evaluate_rua_goal(
            goal_text,
            cubes,
            tcp_pos=tcp,
            gripper_gap_m=gap_m,
            cube_size=self.env.cfg.cube_size,
            **extra_kw,
        )
        held = detect_held_cube(cubes, tcp, gap_m, cube_size=self.env.cfg.cube_size)
        return {
            "held_cube": held,
            "goal_eval": {
                "kind": ev.kind,
                "completed": ev.completed,
                "summary": ev.summary,
                "metrics": ev.metrics,
            },
        }

    def get_latest_frames(self) -> RuaFrameBundle | None:
        with self._frame_cond:
            self._check_encoder()
            return self._cached_bundle

    def _check_encoder(self) -> None:
        if self._encode_error is not None:
            raise RuntimeError("Camera frame encoding failed") from self._encode_error

    def request_fresh_frames(self, timeout_s: float = 0.8) -> RuaFrameBundle | None:
        """Wait for a newly rendered & JPEG-encoded dual-camera frame bundle after current tick."""
        with self._lock:
            request_sim_time = self._sim_time_s
            self._fresh_capture_requested = True
        # An older frame may still be in the JPEG encoder when the request
        # arrives. Only a subsequent simulation tick satisfies the request.
        with self._frame_cond:
            self._frame_cond.wait_for(
                lambda: (
                    self._stop_event.is_set()
                    or self._encode_error is not None
                    or (self._cached_bundle is not None and self._cached_bundle.sim_time_s > request_sim_time)
                ),
                timeout=timeout_s,
            )
            self._check_encoder()
            return self._cached_bundle

    # ------------------------------------------------------------------ Main simulation thread
    def initialize_on_main_thread(self, *, seed: int = 0, randomize_cubes: bool = True) -> None:
        """Reset environment on the main thread and capture the opening camera frame."""
        self._reset_workcell(seed, {"randomize_cubes": bool(randomize_cubes)})
        self._step_count = 0
        self._sim_time_s = 0.0
        self._publish_proprio_and_cubes()
        self._schedule_camera_encode(force=True)
        # Wait briefly for first frame so UI and opening prompt have an image ready immediately.
        with self._frame_cond:
            self._frame_cond.wait_for(
                lambda: self._cached_bundle is not None or self._encode_error is not None, timeout=1.0
            )
            self._check_encoder()

    def _reset_workcell(self, seed: int | None, options: dict[str, Any]) -> None:
        self.env.reset(seed=seed, options=options)
        self._front_camera = None
        if self.is_conveyor and "cube_poses" not in options:
            # Snapshot even unseeded randomized layouts before auto-start can advance the belt.
            self._opening_layout = {
                k: (pos.copy(), quat.copy()) for k, (pos, quat) in self.env.get_cube_poses().items()
            }
        self._home_q = self.env.wrist_q.detach().clone()
        self._home_rot_inv = _quat_to_rot(self._home_q.cpu().numpy()).T
        self._hold_pos = self.env.tcp.detach().clone()
        self._target_q = self._home_q.clone()
        self._hold_q = self._home_q.clone()
        self._gripper_cmd = -1.0
        self._recent_step_ms.clear()
        self._last_tick_end = None
        with self._state_lock:
            self._last_target_uv = None
        # A JPEG from the previous pass may still be encoding when reset returns.
        with self._frame_cond:
            self._frame_generation += 1
            self._cached_bundle = None

    def _cancel_preview(self) -> None:
        if self._preview_speed is not None:
            self.env.set_belt_running(False)
            self._preview_speed = None

    def _conveyor_pass(self, req: _MotionRequest) -> None:
        """Run one deck length in simulation time, independent of wall time and looping."""
        phase = req.params["phase"]
        if req.future.cancelled():
            return
        if phase == "observe":
            speed = _finite(self.env.belt_speed, "speed")
            if abs(speed) <= _MIN_PASS_SPEED:
                raise ValueError("A full observation pass needs a nonzero conveyor speed")
        else:
            speed = self._preview_speed
            if speed is None or self._step_count < self._preview_end_tick:
                raise ValueError("No completed observation pass. Reset the scene and retry")
        duration = CONVEYOR_LENGTH_Y / abs(speed)
        if phase != "pause":
            if (
                self._opening_layout is None
                or self._gripper_cmd > -0.9
                or torch.dist(*self.env.surfaces).item() <= self.env.cfg.cube_size + 0.015
                or math.dist(self.env.tcp.tolist(), TASK_HOME_TCP) > 0.02
                or abs(float(torch.dot(self.env.wrist_q, self._home_q))) < 0.995
            ):
                raise ValueError("Return home with an open gripper or reset the scene before replay")
            home = (TASK_HOME_TCP, self._home_q.cpu().numpy())
            options = {"cube_poses": self._opening_layout, "belt_speed": speed, "belt_running": False}
            for attempt in range(2):
                if phase == "execute" or attempt:
                    # A pose-only rewind can pass every pose check yet lose tabletop
                    # collisions after a full traversal. Rebuild PhysX before restoring
                    # the layout, after the home/gripper checks and outside both clocks.
                    self.env.sim.reset(soft=False)
                self._reset_workcell(None, options)
                if req.future.cancelled() or self._preempt_reason is not None:
                    self._cancel_preview()
                    req.finish(ok=True, preempted=True, reached=False)
                    return
                restored = self.env.get_cube_poses()
                if (
                    _same_pose(home, (self._hold_pos.cpu().numpy(), self._home_q.cpu().numpy()))
                    and restored.keys() == self._opening_layout.keys()
                    and all(_same_pose(pose, restored[key]) for key, pose in self._opening_layout.items())
                ):
                    break
            else:
                raise ValueError("The original scene could not be restored. Reset the scene and retry")
            self._preview_speed = speed if phase == "observe" else None
            self._preview_end_tick = self._step_count + math.ceil(duration / self.env.step_dt)
            self.env.set_belt_running(True)
        else:
            self.env.set_belt_running(False)
        self._publish_proprio_and_cubes()
        req.finish(ok=True, preempted=False, reached=True, sim_time_s=self._sim_time_s, duration_s=duration)

    def _rpy_to_quat(self, roll_rad: float, pitch_rad: float, yaw_rad: float) -> torch.Tensor:
        """Build full 6-DoF world quaternion relative to the upright home wrist frame."""
        assert self._home_q is not None
        r_delta = Rotation.from_euler("xyz", [roll_rad, pitch_rad, yaw_rad], degrees=False)
        q_xyzw = r_delta.as_quat()
        q_wxyz = self._home_q.new_tensor([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        q_out = quat_mul(q_wxyz[None], self._home_q[None])[0]
        return q_out / q_out.norm().clamp(min=1e-8)

    def _apply_rpy_delta_to_quat(
        self, base_q: torch.Tensor, droll_deg: float, dpitch_deg: float, dyaw_deg: float
    ) -> torch.Tensor:
        """Apply incremental world-frame (droll, dpitch, dyaw) degrees to ``base_q``."""
        r_delta = Rotation.from_euler("xyz", [droll_deg, dpitch_deg, dyaw_deg], degrees=True)
        q_xyzw = r_delta.as_quat()
        q_wxyz = base_q.new_tensor([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        q_out = quat_mul(q_wxyz[None], base_q[None])[0]
        return q_out / q_out.norm().clamp(min=1e-8)

    def _quat_to_rpy_deg(self, q_wxyz: np.ndarray) -> tuple[float, float, float]:
        assert self._home_rot_inv is not None
        curr_rot = _quat_to_rot(q_wxyz)
        rel = curr_rot @ self._home_rot_inv
        r, p, y = Rotation.from_matrix(rel).as_euler("xyz", degrees=True)
        return float(r), float(p), float(y)

    def _publish_proprio_and_cubes(self) -> None:
        tcp = self.env.tcp.detach().cpu().numpy()
        wq = self.env.wrist_q.detach().cpu().numpy()
        gap_m = float(torch.dist(*self.env.surfaces).item())
        roll_deg, pitch_deg, yaw_deg = self._quat_to_rpy_deg(wq)
        avg_ms = (
            sum(self._recent_step_ms) / len(self._recent_step_ms)
            if self._recent_step_ms
            else self.env.step_dt * 1000.0
        )
        rtf = (self.env.step_dt * 1000.0 / avg_ms) if avg_ms > 1e-6 else 1.0
        cubes = self.env.get_cube_poses()
        conveyor_state = self.env.get_conveyor_state() if self.is_conveyor else None
        with self._state_lock:
            self._cached_proprio = {
                "eef_pose": {
                    "position": [round(float(v), 4) for v in tcp],
                    "rpy_deg": [round(roll_deg, 1), round(pitch_deg, 1), round(yaw_deg, 1)],
                    "yaw_deg": round(yaw_deg, 1),
                    "quat_wxyz": [round(float(v), 4) for v in wq],
                },
                "gripper": {
                    "gap_m": round(gap_m, 5),
                    "gap_mm": round(gap_m * 1000.0, 1),
                    "command": round(float(self._gripper_cmd), 3),
                    "is_open": bool(gap_m >= self.env.cfg.cube_size + 0.015),
                },
                "timing": {
                    "step_dt_ms": round(self.env.step_dt * 1000.0, 2),
                    "avg_step_ms": round(avg_ms, 2),
                    "realtime_factor": round(rtf, 2),
                    "sim_time_s": round(self._sim_time_s, 2),
                    "step_count": self._step_count,
                    "realtime_sync": True,
                },
                "last_target_uv": list(self._last_target_uv) if self._last_target_uv else None,
            }
            self._cached_cubes = cubes
            self._cache_conveyor_locked(conveyor_state)

    def _begin_motion(self, req: _MotionRequest) -> None:
        self._active_req = req
        p = req.params
        if req.kind == "reset":
            reset_opts: dict[str, Any] = {"randomize_cubes": bool(p.get("randomize_cubes", True))}
            if "belt_speed" in p:
                reset_opts["belt_speed"] = p["belt_speed"]
            if "belt_running" in p:
                reset_opts["belt_running"] = p["belt_running"]
            self._reset_workcell(p.get("seed"), reset_opts)
            self._active_req = None
            self._publish_proprio_and_cubes()
            self._schedule_camera_encode(force=True)
            req.finish(ok=True, preempted=False, reached=True)
            return

        if req.kind == "move":
            assert self._home_q is not None
            if self._target_q is None:
                self._target_q = self._home_q.clone()
            self._move_target_pos = self.env.tcp.new_tensor([p["x"], p["y"], p["z"]])
            if p.get("quat_wxyz") is not None:
                self._target_q = self._home_q.new_tensor(p["quat_wxyz"])
            elif any(p.get(k) is not None for k in ("roll_deg", "pitch_deg", "yaw_deg")):
                cr, cp, cy = self._quat_to_rpy_deg(self._target_q.detach().cpu().numpy())
                r_deg = float(p["roll_deg"]) if p.get("roll_deg") is not None else cr
                p_deg = float(p["pitch_deg"]) if p.get("pitch_deg") is not None else cp
                y_deg = float(p["yaw_deg"]) if p.get("yaw_deg") is not None else cy
                self._target_q = self._rpy_to_quat(
                    math.radians(r_deg), math.radians(p_deg), math.radians(y_deg)
                )
            else:
                dr = float(p.get("droll_deg", 0.0))
                dp = float(p.get("dpitch_deg", 0.0))
                dy = float(p.get("dyaw_deg", 0.0))
                if abs(dr) > 1e-6 or abs(dp) > 1e-6 or abs(dy) > 1e-6:
                    self._target_q = self._apply_rpy_delta_to_quat(self._target_q, dr, dp, dy)
            # Track the full 6-DoF commanded orientation target without re-injecting sensor lag.
            self._move_target_q = self._target_q.clone()
            if p.get("gripper") is not None:
                self._gripper_cmd = float(p["gripper"])
            self._move_steps = 0
            self._move_max_steps = int(p.get("max_steps", 160))
            self._move_pos_tol = float(p.get("pos_tol", 0.004))
            self._move_speed_scale = float(p.get("speed_scale", 1.0))
            return

        if req.kind == "gripper":
            assert self._home_q is not None
            self._hold_pos = self.env.tcp.detach().clone()
            self._hold_q = (self._target_q if self._target_q is not None else self._home_q).clone()
            self._grip_start_cmd = self._gripper_cmd
            self._grip_target_cmd = float(p["command"])
            self._grip_step = 0
            self._grip_total_steps = int(p.get("steps", 16))
            self._grip_hold_tail = 6
            return

        if req.kind == "home":
            assert self._home_q is not None
            # Phase 0: open gripper while holding current pose; Phase 1: move to TASK_HOME_TCP.
            self._home_phase = 0
            self._hold_current_pose()
            self._grip_start_cmd = self._gripper_cmd
            self._grip_target_cmd = -1.0
            self._grip_step = 0
            self._grip_total_steps = 10
            self._grip_hold_tail = 2
            return

    def _hold_current_pose(self) -> None:
        """Discard both stale translation and rotation targets, preserving the gripper."""
        self._hold_pos = self.env.tcp.detach().clone()
        self._hold_q = self.env.wrist_q.detach().clone()
        self._target_q = self._hold_q.clone()

    def _compute_action_for_tick(self) -> torch.Tensor:
        """Compute one Cartesian servo command using the current measured pose."""
        target_pos, target_q = self._hold_pos, self._hold_q
        speed = 1.0
        req = self._active_req
        if req is not None:
            if req.kind == "gripper" or (req.kind == "home" and self._home_phase == 0):
                self._grip_step += 1
                alpha = min(self._grip_step / self._grip_total_steps, 1.0)
                self._gripper_cmd = self._grip_start_cmd + alpha * (
                    self._grip_target_cmd - self._grip_start_cmd
                )
            else:
                target_pos, target_q = self._move_target_pos, self._move_target_q
                speed = self._move_speed_scale
        assert target_pos is not None and target_q is not None
        pos_err, rot_err = compute_pose_error(
            self.env.tcp[None], self.env.wrist_q[None], target_pos[None], target_q[None]
        )
        act = torch.empty((1, 7), device=self.env.device)
        act[:, :3] = (pos_err / POSITION_STEP_M).clamp(-speed, speed)
        act[:, 3:6] = (rot_err / ROTATION_STEP_RAD).clamp(-speed, speed)
        act[:, 6] = self._gripper_cmd
        return act

    def _check_motion_after_step(self) -> dict[str, Any] | None:
        """Evaluate the resulting pose, including the final allowed control tick."""
        req = self._active_req
        if req is None:
            return None
        req.steps_taken += 1
        if req.kind == "gripper" or (req.kind == "home" and self._home_phase == 0):
            if self._grip_step < self._grip_total_steps + self._grip_hold_tail:
                return None
            if req.kind == "gripper":
                return {
                    "ok": True,
                    "preempted": False,
                    "reached": True,
                    "gripper_cmd": round(self._gripper_cmd, 3),
                }
            # Home starts rotating only after the gripper has opened in place.
            assert self._home_q is not None
            self._home_phase = 1
            self._move_target_pos = self.env.tcp.new_tensor(TASK_HOME_TCP)
            self._target_q = self._home_q.clone()
            self._move_target_q = self._target_q.clone()
            self._move_steps = 0
            self._move_max_steps = 160
            self._move_pos_tol = 0.004
            self._move_speed_scale = 1.0
            return None

        assert self._move_target_pos is not None and self._move_target_q is not None
        self._move_steps += 1
        pos_err, rot_err = compute_pose_error(
            self.env.tcp[None], self.env.wrist_q[None], self._move_target_pos[None], self._move_target_q[None]
        )
        pos_m, rot_rad = torch.stack((pos_err.norm(), rot_err.norm())).tolist()
        reached = pos_m < self._move_pos_tol and rot_rad < self._move_rot_tol
        if reached:
            self._hold_pos = self._move_target_pos.clone()
            self._hold_q = self._move_target_q.clone()
        elif self._move_steps >= self._move_max_steps:
            self._hold_current_pose()
        else:
            return None
        return {
            "ok": reached,
            "preempted": False,
            "reached": reached,
            "error": None if reached else "motion_timeout",
            "pos_error_m": round(pos_m, 5),
            "rot_error_rad": round(rot_rad, 5),
        }

    def step_once_on_main_thread(self) -> None:
        """Advance the simulator by exactly ONE 30 Hz 1:1 realtime tick."""
        with self._lock:
            reason, self._preempt_reason = self._preempt_reason, None
            new_req, self._pending_req = self._pending_req, None
            force_capture, self._fresh_capture_requested = self._fresh_capture_requested, False
            conveyor_cmds, self._pending_conveyor_cmds = self._pending_conveyor_cmds, []

        if reason is not None or (new_req is not None and new_req.kind == "reset"):
            self._cancel_preview()
        if conveyor_cmds and self.is_conveyor:
            for cmd, fut in conveyor_cmds:
                if fut.cancelled():
                    continue
                try:
                    if self._preview_speed is not None:
                        raise ValueError("Conveyor controls are locked during observation and analysis")
                    if "speed" in cmd:
                        self.env.set_belt_speed(cmd["speed"])
                    if "running" in cmd:
                        self.env.set_belt_running(cmd["running"])
                    st = self.env.get_conveyor_state()
                    with self._state_lock:
                        self._cache_conveyor_locked(st)
                    if not fut.done():
                        fut.set_result({"supported": True, **st})
                except Exception as exc:
                    if not fut.done():
                        fut.set_exception(exc)

        # A stop or goal switch freezes the measured 6-DoF pose. Consecutive
        # updates within one trajectory keep the previous commanded orientation.
        if reason is not None:
            self._hold_current_pose()
        if self._active_req is not None and (reason is not None or new_req is not None):
            self._active_req.finish(ok=True, preempted=True, reached=False, reason=reason or "superseded")
            self._active_req = None
            force_capture = True
        if new_req is not None and new_req.kind == "conveyor_pass":
            try:
                self._conveyor_pass(new_req)
                force_capture = True
            except Exception as exc:
                self._cancel_preview()
                if not new_req.future.done():
                    new_req.future.set_exception(exc)
        elif new_req is not None and self._preview_speed is not None:
            new_req.finish(ok=False, preempted=False, reached=False, error="observation_in_progress")
        elif new_req is not None:
            self._begin_motion(new_req)

        self.env.step(self._compute_action_for_tick())
        result = self._check_motion_after_step()
        self._step_count += 1
        self._sim_time_s = self._step_count * self.env.step_dt
        if self._preview_speed is not None and self._step_count == self._preview_end_tick:
            self.env.set_belt_running(False)
            force_capture = True
        # Consecutive tick timestamps include servo, rendering, recorder and
        # snapshot costs. Timing env.step alone excludes work between steps.
        now = time.perf_counter()
        if self._last_tick_end is not None:
            self._recent_step_ms.append((now - self._last_tick_end) * 1000.0)
            del self._recent_step_ms[:-60]
        self._last_tick_end = now

        self._publish_proprio_and_cubes()

        if self.recorder is not None:
            with self._state_lock:
                hdr, st, comp = self._hud_header, self._hud_status, self._hud_completed
                ov = dict(self._hud_overlay) if self._hud_overlay is not None else None
                proprio = dict(self._cached_proprio)
            if ov is not None and proprio:
                eef = proprio.get("eef_pose", {})
                ov["tcp"] = list(eef.get("position", [0.0, 0.0, 0.0]))
                ov["rpy_deg"] = list(eef.get("rpy_deg", [0.0, 0.0, float(eef.get("yaw_deg", 0.0))]))
                ov["gap_mm"] = float(proprio.get("gripper", {}).get("gap_mm", 85.0))
                ov["rtf"] = float(proprio.get("timing", {}).get("realtime_factor", 1.0))
            self.recorder.capture(
                self.env,
                self._step_count,
                header_text=hdr,
                status_override=st,
                completed_override=comp,
                overlay=ov,
            )

        if result is not None:
            assert self._active_req is not None
            self._active_req.finish(**result)
            self._active_req = None
            force_capture = True

        if force_capture or (self._step_count % self._ui_capture_every == 0):
            self._schedule_camera_encode(force=force_capture)

    # ------------------------------------------------------------------ Async pinned-memory camera encode
    def _schedule_camera_encode(self, *, force: bool = False) -> None:
        self._check_encoder()
        wall_ts = time.time()
        sensors = self.env.scene.sensors
        front = sensors["table_cam"].data
        d435_t = front.output["rgb"][0, :, :, :3].detach().contiguous()
        wrist_data = sensors["wrist_cam"].data
        wrist_t = wrist_data.output["rgb"][0, :, :, :3].detach().contiguous()
        tensors = (d435_t, wrist_t)
        if self.spatial_mode != "rgb":
            if self._front_camera is None:
                # The front camera is fixed for the duration of a scene generation.
                self._front_camera = FrontCamera(
                    front.intrinsic_matrices[0].detach().cpu().numpy(),
                    front.pos_w[0].detach().cpu().numpy(),
                    front.quat_w_ros[0].detach().cpu().numpy(),
                    CAMERA_CLIP,
                )
            tensors += (front.output["distance_to_image_plane"][0].detach().contiguous(),)
        with self._state_lock:
            target_uv = self._last_target_uv
            proprio = dict(self._cached_proprio)
        tcp_shadow_uv: tuple[float, float] | None = None
        wrist_uv: tuple[float, float] | None = None
        if proprio and proprio.get("eef_pose", {}).get("position"):
            tcp = proprio["eef_pose"]["position"]
            # A fixed world reference keeps both markers independent of task geometry and grasp state.
            ref_plane_z = 0.0
            try:
                tcp_shadow_uv = world_to_pixel((tcp[0], tcp[1], ref_plane_z))
            except ValueError:
                tcp_shadow_uv = None
            # Project the same reference point into the tilted wrist camera.
            wrist_pose = torch.cat((wrist_data.pos_w[0], wrist_data.quat_w_ros[0])).detach().cpu().numpy()
            wrist_uv = wrist_shadow_pixel(tuple(tcp), wrist_pose[:3], wrist_pose[3:], plane_z=ref_plane_z)
        sim_t = self._sim_time_s

        if all(t.is_cuda for t in tensors):
            shapes = tuple(tuple(t.shape) for t in tensors)
            if self._pinned_pool is None or self._pinned_shapes != shapes:
                pool: queue.Queue[tuple[torch.Tensor, ...]] = queue.Queue()
                for _ in range(3):
                    pool.put(tuple(torch.empty_like(t, device="cpu", pin_memory=True) for t in tensors))
                self._pinned_pool = pool
                self._pinned_shapes = shapes
            pool = self._pinned_pool
            try:
                slot = pool.get_nowait()
            except queue.Empty:
                if not force:
                    return
                slot = pool.get(timeout=0.5)
            for dest, src in zip(slot, tensors, strict=True):
                dest.copy_(src, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            job = (tuple(t.numpy() for t in slot), self._front_camera, ev, (pool, slot))
        else:
            job = (tuple(t.cpu().numpy().copy() for t in tensors), self._front_camera, None, None)

        # Pair the camera images and their TCP overlay with the exact same
        # proprioception snapshot, even if JPEG encoding finishes ticks later.
        job = (*job, target_uv, tcp_shadow_uv, wrist_uv, sim_t, wall_ts, proprio, self._frame_generation)
        old_release = None
        with self._encode_cond:
            if self._encode_job is not None:
                old_release = self._encode_job[3]
            self._encode_job = job
            self._encode_cond.notify()
        if old_release is not None:
            old_pool, old_slot = old_release
            old_pool.put(old_slot)

    def _jpeg_encoder_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._encode_cond:
                while self._encode_job is None and not self._stop_event.is_set():
                    self._encode_cond.wait(timeout=0.3)
                if self._encode_job is None:
                    return
                job = self._encode_job
                self._encode_job = None

            (
                images,
                camera,
                cuda_ev,
                release_info,
                target_uv,
                tcp_shadow_uv,
                wrist_uv,
                sim_t,
                wall_ts,
                proprio,
                generation,
            ) = job
            try:
                if cuda_ev is not None:
                    cuda_ev.synchronize()
                d435_np, wrist_np = images[:2]
                spatial = (
                    FrontSpatialFrame(self.spatial_mode, camera, images[2], d435_np)
                    if camera is not None
                    else None
                )
                d435_raw_jpg = encode_rgb_jpeg(d435_np, quality=84)
                wrist_raw_jpg = encode_rgb_jpeg(wrist_np, quality=84)
                d435_vlm_jpg = encode_rgb_jpeg(
                    annotate_d435_for_vlm(d435_np, last_target_uv=target_uv, tcp_shadow_uv=tcp_shadow_uv),
                    quality=86,
                )
                wrist_vlm_jpg = encode_rgb_jpeg(
                    annotate_wrist_for_vlm(wrist_np, tcp_shadow_uv=wrist_uv), quality=86
                )
            except Exception as exc:
                with self._frame_cond:
                    self._encode_error = exc
                    self._frame_cond.notify_all()
                return
            finally:
                if release_info is not None:
                    pool, slot = release_info
                    pool.put(slot)

            with self._frame_cond:
                if generation != self._frame_generation:
                    continue
                self._frame_seq += 1
                self._cached_bundle = RuaFrameBundle(
                    d435_jpeg=d435_raw_jpg,
                    wrist_jpeg=wrist_raw_jpg,
                    d435_vlm_jpeg=d435_vlm_jpg,
                    wrist_vlm_jpeg=wrist_vlm_jpg,
                    seq=self._frame_seq,
                    sim_time_s=sim_t,
                    wall_ts=wall_ts,
                    proprio=proprio,
                    spatial=spatial,
                )
                self._frame_cond.notify_all()

    def stop(self) -> None:
        self._stop_event.set()
        with self._encode_cond:
            self._encode_cond.notify_all()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._encode_thread.join(timeout=2.0)
