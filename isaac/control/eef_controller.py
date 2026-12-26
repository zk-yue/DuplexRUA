"""Absolute EEF-pose robot control interface on top of pure-PhysX RgbStackEnv."""

from __future__ import annotations

import math
import queue
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from isaaclab.utils.math import compute_pose_error, quat_mul
from scipy.spatial.transform import Rotation

from isaac.tasks.rgb_stack_spec import TASK_HOME_TCP
from isaac.workcell.geometry import AIM, EYE, POSITION_STEP_M, ROTATION_STEP_RAD

from .protocol import EEF_WORKSPACE_LIMITS, clamp_eef_position, normalize_quat_wxyz, resolve_gripper_command
from .server import encode_rgb_jpeg

if TYPE_CHECKING:
    from isaac.tasks.rgb_stack import RgbStackEnv


def _quat_to_rot(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _cube_yaw_deg(quat_wxyz: np.ndarray) -> tuple[float, float]:
    """Return (yaw_deg, yaw_mod90_deg) where yaw_mod90_deg is wrapped to [-45, 45]."""
    yaw_rad = float(Rotation.from_matrix(_quat_to_rot(quat_wxyz)).as_euler("xyz")[2])
    yaw_mod90 = ((yaw_rad + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    return math.degrees(yaw_rad), math.degrees(yaw_mod90)


class EefPoseController:
    """High-level absolute EEF-pose & gripper controller wrapping RgbStackEnv."""

    def __init__(
        self,
        env: RgbStackEnv,
        *,
        on_progress: Callable[[EefPoseController], None] | None = None,
        progress_interval: int = 6,
    ):
        self.env = env
        self._on_progress = on_progress
        self._progress_interval = max(1, int(progress_interval))
        self._home_q: torch.Tensor | None = None
        self._home_rot_inv: np.ndarray | None = None
        self._gripper_cmd: float = -1.0
        self._episode_steps: int = 0
        self._total_step_wall_s: float = 0.0
        self._last_step_ms: float = 0.0
        self._overview_positioned: bool = False
        self._pinned_free: queue.Queue[dict[str, torch.Tensor]] | None = None
        self._pinned_shapes: dict[str, tuple[int, ...]] | None = None

    def reset_scene(
        self,
        *,
        instruction: str | None = None,
        order: list[str] | tuple[str, str, str] | None = None,
        seed: int | None = None,
        randomize_cubes: bool | None = None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if instruction is not None:
            options["instruction"] = instruction
        if order is not None:
            options["order"] = tuple(order)
        if randomize_cubes is not None:
            options["randomize_cubes"] = bool(randomize_cubes)

        self.env.reset(seed=seed, options=options or None)
        self._gripper_cmd = -1.0
        self._episode_steps = 0
        self._total_step_wall_s = 0.0
        self._last_step_ms = 0.0
        self._home_q = self.env.wrist_q.detach().clone()
        self._home_rot_inv = _quat_to_rot(self._home_q.cpu().numpy()).T
        self._position_overview_camera()
        self._emit_progress()
        return self.get_state()

    def _position_overview_camera(self):
        if "overview" in self.env.scene.sensors and not self._overview_positioned:
            cam = self.env.scene.sensors["overview"]
            cam.set_world_poses_from_view(
                torch.tensor([EYE], device=self.env.device),
                torch.tensor([AIM], device=self.env.device),
            )
            for _ in range(4):
                self.env.sim.render()
            self._overview_positioned = True

    def _ensure_initialized(self):
        if self._home_q is None:
            self.reset_scene()

    def _emit_progress(self):
        if self._on_progress is not None:
            self._on_progress(self)

    def _current_yaw_rad(self) -> float:
        self._ensure_initialized()
        curr_rot = _quat_to_rot(self.env.wrist_q.detach().cpu().numpy())
        rel_rot = curr_rot @ self._home_rot_inv
        return float(Rotation.from_matrix(rel_rot).as_euler("xyz")[2])

    @staticmethod
    def _rotate_yaw(base_q: torch.Tensor, yaw_rad: float) -> torch.Tensor:
        if not math.isfinite(yaw_rad):
            raise ValueError("Yaw must be finite")
        half = yaw_rad / 2.0
        q_yaw = base_q.new_tensor([math.cos(half), 0.0, 0.0, math.sin(half)])
        return quat_mul(q_yaw[None], base_q[None])[0]

    def _step_raw(self, action: torch.Tensor):
        t0 = time.perf_counter()
        self.env.step(action)
        dt_wall = time.perf_counter() - t0
        self._episode_steps += 1
        self._total_step_wall_s += dt_wall
        self._last_step_ms = dt_wall * 1000.0
        if self._episode_steps % self._progress_interval == 0:
            self._emit_progress()

    def _servo_step(self, pos_err: torch.Tensor, rot_err: torch.Tensor, grip: float):
        action = torch.empty((1, 7), device=self.env.device)
        action[:, :3] = (pos_err / POSITION_STEP_M).clamp(-1.0, 1.0)
        action[:, 3:6] = (rot_err / ROTATION_STEP_RAD).clamp(-1.0, 1.0)
        action[:, 6] = grip
        self._gripper_cmd = grip
        self._step_raw(action)

    def get_state(self) -> dict[str, Any]:
        self._ensure_initialized()
        tcp = self.env.tcp.detach().cpu().numpy()
        wrist_q = self.env.wrist_q.detach().cpu().numpy()
        yaw_rad = self._current_yaw_rad()
        gap_m = float(torch.dist(*self.env.surfaces).item())

        task_raw = self.env.extras.get("task", {})
        cubes: dict[str, Any] = {}
        for color, (pos, quat) in self.env.get_cube_poses().items():
            yaw_deg, yaw_mod90_deg = _cube_yaw_deg(quat)
            cubes[color] = {
                "pos": [round(float(v), 5) for v in pos],
                "quat_wxyz": [round(float(v), 5) for v in quat],
                "yaw_deg": round(yaw_deg, 2),
                "yaw_mod90_deg": round(yaw_mod90_deg, 2),
            }

        avg_ms = (self._total_step_wall_s / self._episode_steps) * 1000.0 if self._episode_steps > 0 else 0.0
        rtf = (self.env.step_dt * 1000.0 / avg_ms) if avg_ms > 1e-6 else 0.0
        realtime_enabled = self.env.cfg.realtime

        return {
            "mode": {"realtime": realtime_enabled},
            "eef_pose": {
                "position": [round(float(v), 5) for v in tcp],
                "quat_wxyz": [round(float(v), 5) for v in wrist_q],
                "yaw_rad": round(yaw_rad, 4),
                "yaw_deg": round(math.degrees(yaw_rad), 2),
            },
            "gripper": {
                "gap_m": round(gap_m, 5),
                "command": round(float(self._gripper_cmd), 3),
                "is_open": bool(gap_m >= self.env.cfg.cube_size + 0.015),
            },
            "timing": {
                "step_dt_ms": round(self.env.step_dt * 1000.0, 2),
                "last_step_ms": round(self._last_step_ms, 2),
                "avg_step_ms": round(avg_ms, 2),
                "realtime_factor": round(rtf, 2),
                "realtime_sync": realtime_enabled,
            },
            "task": {
                "instruction": self.env.instruction,
                "target_order": list(self.env.target_order),
                "base_on_table": bool(task_raw.get("base_on_table", False)),
                "stage1_stacked": bool(task_raw.get("stage1_stacked", False)),
                "stage2_stacked": bool(task_raw.get("stage2_stacked", False)),
                "all_stacked": bool(task_raw.get("all_stacked", False)),
                "released": bool(task_raw.get("released", False)),
                "success": bool(task_raw.get("success", False)),
                "held_steps": int(task_raw.get("held_steps", 0)),
                "success_hold_steps": int(self.env.cfg.success_hold_steps),
                "task_completed": bool(task_raw.get("task_completed", False)),
                "reward": round(float(task_raw.get("reward", 0.0)), 4),
                "xy_errors_m": [round(float(v), 5) for v in task_raw.get("xy_errors_m", [0.0, 0.0])],
                "z_errors_m": [round(float(v), 5) for v in task_raw.get("z_errors_m", [0.0, 0.0])],
                "tilt_deg": {k: round(float(v), 3) for k, v in task_raw.get("tilt_deg", {}).items()},
                "cube_poses": cubes,
            },
            "cube_size_m": float(self.env.cfg.cube_size),
            "workspace_limits": {k: list(v) for k, v in EEF_WORKSPACE_LIMITS.items()},
            "step_count": int(self._episode_steps),
        }

    def _camera_tensors(self) -> dict[str, torch.Tensor]:
        self._ensure_initialized()
        sensors = self.env.scene.sensors
        frames = {}
        for name, key in (("d435", "table_cam"), ("wrist", "wrist_cam"), ("overview", "overview")):
            if key not in sensors:
                continue
            cam = sensors[key]
            if key == "overview":
                cam.update(self.env.physics_dt, force_recompute=True)
            frames[name] = cam.data.output["rgb"][0, :, :, :3].detach().contiguous()
        return frames

    def capture_cameras_async(
        self,
    ) -> tuple[dict[str, np.ndarray], Any, Callable[[], None]] | None:
        """Schedule non-blocking GPU->CPU copy into pinned host buffers for background JPEG encoding.

        Returns ``(frames_dict, cuda_event, release_fn)``, or ``None`` if all pinned slots are
        currently busy (caller can skip that intermediate preview frame without stalling).
        """
        tensors = self._camera_tensors()
        if not tensors:
            return ({}, None, lambda: None)

        if all(t.device.type == "cuda" for t in tensors.values()):
            shapes = {k: tuple(t.shape) for k, t in tensors.items()}
            if self._pinned_free is None or self._pinned_shapes != shapes:
                pool: queue.Queue[dict[str, torch.Tensor]] = queue.Queue()
                for _ in range(3):
                    pool.put(
                        {k: torch.empty(s, dtype=torch.uint8, pin_memory=True) for k, s in shapes.items()}
                    )
                self._pinned_free = pool
                self._pinned_shapes = shapes
            pool = self._pinned_free
            try:
                slot = pool.get_nowait()
            except queue.Empty:
                return None
            frames: dict[str, np.ndarray] = {}
            for k, t in tensors.items():
                slot[k].copy_(t, non_blocking=True)
                frames[k] = slot[k].numpy()
            ev = torch.cuda.Event()
            ev.record()
            return (frames, ev, lambda p=pool, s=slot: p.put(s))

        frames = {k: t.cpu().numpy().copy() for k, t in tensors.items()}
        return (frames, None, lambda: None)

    def capture_cameras_rgb(self) -> dict[str, np.ndarray]:
        """Copy latest uint8 RGB frames from active camera sensors (synchronous)."""
        return {key: tensor.to("cpu", copy=True).numpy() for key, tensor in self._camera_tensors().items()}

    def capture_cameras_jpeg(self) -> dict[str, bytes]:
        """Render and JPEG-encode front D435, wrist, and optional overview camera images."""
        rgb_frames = self.capture_cameras_rgb()
        return {
            name: encode_rgb_jpeg(img.astype(np.uint8, copy=False), quality=82 if name == "overview" else 84)
            for name, img in rgb_frames.items()
        }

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
        rot_tol: float = 0.04,
    ) -> dict[str, Any]:
        """Move TCP closed-loop to target absolute EEF pose."""
        self._ensure_initialized()
        cx, cy, cz = clamp_eef_position((x, y, z))
        target_pos = self.env.tcp.new_tensor([cx, cy, cz])[None]

        if quat_wxyz is not None:
            target_q = self.env.wrist_q.new_tensor(normalize_quat_wxyz(quat_wxyz))[None]
        elif yaw_deg is not None:
            target_q = self._rotate_yaw(self._home_q, math.radians(float(yaw_deg)))[None]
        else:
            target_q = self.env.wrist_q.detach().clone()[None]

        if not all(math.isfinite(t) and t > 0 for t in (pos_tol, rot_tol)):
            raise ValueError("Position and rotation tolerances must be finite and positive")
        max_steps = max(1, min(int(max_steps), 300))
        start_grip = self._gripper_cmd
        end_grip = start_grip if gripper is None else resolve_gripper_command(gripper)
        # A pose already within tolerance must still execute a requested change of grip.
        # Ramp while moving, allowing the same settling time as set_gripper().
        grip_steps = 18 if start_grip != end_grip else 0
        min_steps = grip_steps + 6 if grip_steps else 0
        steps_taken = 0
        while True:
            pos_err, rot_err = compute_pose_error(
                self.env.tcp[None], self.env.wrist_q[None], target_pos, target_q
            )
            pos_err_m, rot_err_rad = torch.stack((pos_err.norm(), rot_err.norm())).tolist()
            reached = pos_err_m < pos_tol and rot_err_rad < rot_tol and steps_taken >= min_steps
            if reached or steps_taken >= max_steps:
                break
            grip = end_grip
            if steps_taken < grip_steps:
                grip = start_grip + (end_grip - start_grip) * (steps_taken + 1) / grip_steps
            self._servo_step(pos_err, rot_err, grip)
            steps_taken += 1

        self._emit_progress()
        return {
            "reached": reached,
            "steps_taken": steps_taken,
            "target_position": [round(cx, 5), round(cy, 5), round(cz, 5)],
            "pos_error_m": round(pos_err_m, 5),
            "rot_error_rad": round(rot_err_rad, 5),
            "state": self.get_state(),
        }

    def move_eef_delta(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        dyaw_deg: float = 0.0,
        gripper: float | str | None = None,
    ) -> dict[str, Any]:
        """Jog TCP by a Cartesian + yaw increment in world coordinates."""
        self._ensure_initialized()
        tcp = self.env.tcp.detach().cpu().numpy()
        # World-Z jogging must preserve roll and pitch set by a prior quaternion command.
        target_q = self._rotate_yaw(self.env.wrist_q, math.radians(float(dyaw_deg)))
        return self.move_eef_pose(
            float(tcp[0]) + float(dx),
            float(tcp[1]) + float(dy),
            float(tcp[2]) + float(dz),
            quat_wxyz=target_q.tolist(),
            gripper=gripper,
            max_steps=60,
        )

    def set_gripper(self, command: float | str, steps: int = 18) -> dict[str, Any]:
        """Smoothly actuate the gripper while holding the current EEF pose."""
        self._ensure_initialized()
        target_cmd = resolve_gripper_command(command)
        start_cmd = self._gripper_cmd
        steps = max(1, min(int(steps), 60))

        hold_pos = self.env.tcp.detach().clone()[None]
        hold_q = self.env.wrist_q.detach().clone()[None]

        for i in range(steps + 6):
            cmd = start_cmd + (target_cmd - start_cmd) * (i + 1) / steps if i < steps else target_cmd
            pos_err, rot_err = compute_pose_error(
                self.env.tcp[None], self.env.wrist_q[None], hold_pos, hold_q
            )
            self._servo_step(pos_err, rot_err, cmd)

        self._emit_progress()
        return {
            "gripper_cmd": round(target_cmd, 3),
            "state": self.get_state(),
        }

    def go_home(self) -> dict[str, Any]:
        """Open gripper and move TCP safely to center-tabletop Home (0.45, 0.00, 0.25)."""
        self.set_gripper("open", steps=10)
        return self.move_eef_pose(
            TASK_HOME_TCP[0], TASK_HOME_TCP[1], TASK_HOME_TCP[2], yaw_deg=0.0, gripper="open", max_steps=160
        )

    def wait_steps(self, steps: int = 12) -> dict[str, Any]:
        """Hold current EEF pose and gripper for N control steps."""
        self._ensure_initialized()
        steps = max(1, min(int(steps), 60))
        hold_pos = self.env.tcp.detach().clone()[None]
        hold_q = self.env.wrist_q.detach().clone()[None]
        for _ in range(steps):
            pos_err, rot_err = compute_pose_error(
                self.env.tcp[None], self.env.wrist_q[None], hold_pos, hold_q
            )
            self._servo_step(pos_err, rot_err, self._gripper_cmd)
        self._emit_progress()
        return {"steps_held": steps, "state": self.get_state()}

    def dispatch_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch an LLM tool call directly on the controller."""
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
            return self.set_gripper(command=args["command"], steps=int(args.get("steps", 18)))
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
