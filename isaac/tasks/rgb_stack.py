"""Language-conditioned RGB cube stacking task on the UR5 workcell (pure PhysX)."""

from __future__ import annotations

import math
import time

import gymnasium as gym
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import PhysxCfg, PinholeCameraCfg, RenderCfg, RigidBodyMaterialCfg, SimulationCfg
from isaaclab.utils import configclass
from pxr import PhysxSchema, UsdGeom, UsdLux

from isaac.workcell.cartesian import CartesianControl
from isaac.workcell.geometry import AIM, ARM_JOINT_NAMES, CAMERA_APERTURE_MM, EYE
from isaac.workcell.scene import WorkcellSceneCfg

from .rgb_stack_spec import (
    CUBE_COLORS,
    CUBE_DENSITY,
    CUBE_RGB,
    CUBE_SIZE,
    DEFAULT_CUBE_XY,
    DEFAULT_RELEASE_CLEARANCE,
    DEFAULT_TILT_DEG,
    DEFAULT_XY_TOL,
    DEFAULT_Z_TOL,
    MIN_CUBE_SEPARATION,
    SPAWN_X_RANGE,
    SPAWN_Y_RANGE,
    SPAWN_YAW_RANGE,
    TASK_CAMERA_SIZE,
    TASK_HOME_DEG,
    WRIST_CAM_CLIP,
    WRIST_CAM_FOCAL_MM,
    WRIST_CAM_POS,
    WRIST_CAM_ROS_WXYZ,
    sample_cube_poses,
)
from .stack_episode import StackEpisode


def _cube_cfg(
    objects_path: str, color: str, size: float = CUBE_SIZE, density: float = CUBE_DENSITY
) -> RigidObjectCfg:
    x, y = DEFAULT_CUBE_XY[color]
    return RigidObjectCfg(
        prim_path=f"{objects_path}/{color}_cube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, size / 2.0 + 0.0005)),
        spawn=sim_utils.CuboidCfg(
            size=(size, size, size),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=2,
                max_depenetration_velocity=2.0,
                linear_damping=0.5,
                angular_damping=0.5,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=density * size**3),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.5,
                dynamic_friction=1.2,
                restitution=0.0,
                friction_combine_mode="max",
                restitution_combine_mode="min",
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=CUBE_RGB[color],
                roughness=0.45,
                metallic=0.0,
            ),
        ),
    )


@configclass
class RgbStackSceneCfg(WorkcellSceneCfg):
    """Front and wrist RGB cameras with the gripper centered over the table."""

    wrist_cam: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/UR5/wrist_3_link/wrist_cam",
        update_period=0.0,
        update_latest_camera_pose=True,
        width=TASK_CAMERA_SIZE[0],
        height=TASK_CAMERA_SIZE[1],
        data_types=["rgb"],
        spawn=PinholeCameraCfg(
            focal_length=WRIST_CAM_FOCAL_MM,
            focus_distance=400.0,
            horizontal_aperture=CAMERA_APERTURE_MM,
            clipping_range=WRIST_CAM_CLIP,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=WRIST_CAM_POS,
            rot=WRIST_CAM_ROS_WXYZ,
            convention="ros",
        ),
    )

    def __post_init__(self):
        super().__post_init__()
        self.robot.init_state.joint_pos.update(
            {name: math.radians(angle) for name, angle in zip(ARM_JOINT_NAMES, TASK_HOME_DEG, strict=True)}
        )
        self.table_cam.width = TASK_CAMERA_SIZE[0]
        self.table_cam.height = TASK_CAMERA_SIZE[1]
        # Use firmer gains for grasping while retaining the 5 Nm drive limit.
        self.robot.actuators["gripper"].stiffness = 250.0
        self.robot.actuators["gripper"].damping = 25.0


@configclass
class RgbStackCfg(DirectRLEnvCfg):
    """Configuration for the pure-PhysX language-conditioned RGB cube stacking task."""

    scene: RgbStackSceneCfg = RgbStackSceneCfg(num_envs=1, env_spacing=1.5)
    viewer: ViewerCfg = ViewerCfg(eye=EYE, lookat=AIM)
    ui_window_class_type = None
    overview: bool = False
    decimation: int = 4
    episode_length_s: float = 240.0
    episode_timeout_enabled: bool = True
    realtime: bool = False

    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(7,))
    observation_space = {
        "state": 14,
        "table_rgb": [TASK_CAMERA_SIZE[1], TASK_CAMERA_SIZE[0], 3],
        "wrist_rgb": [TASK_CAMERA_SIZE[1], TASK_CAMERA_SIZE[0], 3],
        "goal_order": [3, 3],
    }

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        render=RenderCfg(rendering_mode="quality", antialiasing_mode="FXAA"),
        physx=PhysxCfg(
            enable_ccd=True,
            gpu_max_rigid_contact_count=2**16,
            gpu_found_lost_pairs_capacity=2**16,
            gpu_found_lost_aggregate_pairs_capacity=2**16,
            gpu_total_aggregate_pairs_capacity=2**16,
        ),
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=0.8,
            friction_combine_mode="max",
            restitution_combine_mode="min",
            restitution=0.0,
        ),
    )

    cube_size: float = CUBE_SIZE
    cube_mass_density: float = CUBE_DENSITY
    ground_height: float = 0.0

    randomize_cubes: bool = True
    randomize_order: bool = True
    target_order: tuple[str, str, str] | None = None
    instruction: str | None = None
    language: str = "zh"

    spawn_x_range: tuple[float, float] = SPAWN_X_RANGE
    spawn_y_range: tuple[float, float] = SPAWN_Y_RANGE
    spawn_yaw_range: tuple[float, float] = SPAWN_YAW_RANGE
    min_cube_separation: float = MIN_CUBE_SEPARATION

    xy_tol: float = DEFAULT_XY_TOL
    z_tol: float = DEFAULT_Z_TOL
    tilt_tol_deg: float = DEFAULT_TILT_DEG
    release_clearance_m: float = DEFAULT_RELEASE_CLEARANCE
    success_hold_steps: int = 8
    terminate_on_success: bool = False


class RgbStackEnv(StackEpisode, CartesianControl, DirectRLEnv):
    """UR5 workcell with three PhysX RGB cubes and language-specified stack ordering."""

    cfg: RgbStackCfg

    def __init__(self, cfg: RgbStackCfg | None = None, render_mode=None, **kwargs):
        cfg = RgbStackCfg() if cfg is None else cfg
        if cfg.scene.num_envs != 1:
            raise ValueError("RGB stacking operates on one workcell per process.")
        self.cubes: dict[str, RigidObject] = {}
        self._next_step_deadline: float | None = None
        self._overview_positioned: bool = False

        super().__init__(cfg, render_mode, **kwargs)

        self._init_cartesian_control()

    def _setup_scene(self):
        base, stage = self.scene.env_prim_paths[0], self.scene.stage
        key = UsdLux.DistantLight.Define(stage, f"{base}/Key")
        key.CreateIntensityAttr(1700.0)
        key.CreateAngleAttr(12.0)
        key.AddRotateXYZOp().Set((32.0, 22.0, 0.0))
        objects_path = f"{base}/Objects"
        UsdGeom.Xform.Define(stage, objects_path)

        self.robot = self.scene.articulations["robot"]
        for color in CUBE_COLORS:
            cube = RigidObject(_cube_cfg(objects_path, color, self.cfg.cube_size, self.cfg.cube_mass_density))
            # Scene-level CCD alone does not opt dynamic bodies into swept collision checks.
            if self.cfg.sim.physx.enable_ccd:
                prim = stage.GetPrimAtPath(cube.cfg.prim_path)
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateEnableCCDAttr(True)
            self.cubes[color] = cube
            self.scene.rigid_objects[f"{color}_cube"] = cube

        if self.cfg.overview:
            self.scene.sensors["overview"] = Camera(
                CameraCfg(
                    prim_path=f"{base}/Overview",
                    width=TASK_CAMERA_SIZE[0],
                    height=TASK_CAMERA_SIZE[1],
                    data_types=["rgb"],
                    spawn=PinholeCameraCfg(focal_length=24.0, clipping_range=(0.02, 6.0)),
                )
            )

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        options = self._pending_reset_options

        q = self.robot.data.default_joint_pos
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)

        self._reset_stack_goal()

        randomize_cubes = bool(options.get("randomize_cubes", self.cfg.randomize_cubes))
        explicit_poses = options.get("cube_poses")
        if explicit_poses is not None:
            target_poses = {
                c: (
                    tuple(float(v) for v in explicit_poses[c][0]),
                    tuple(float(v) for v in explicit_poses[c][1]),
                )
                for c in CUBE_COLORS
            }
        else:
            target_poses = sample_cube_poses(
                self._rng,
                randomize=randomize_cubes,
                cube_size=self.cfg.cube_size,
                ground_height=self.cfg.ground_height,
                clearance=0.0005,
                x_range=self.cfg.spawn_x_range,
                y_range=self.cfg.spawn_y_range,
                yaw_range=self.cfg.spawn_yaw_range,
                min_separation=self.cfg.min_cube_separation,
            )

        for color, (pos, quat) in target_poses.items():
            cube = self.cubes[color]
            root_state = torch.zeros((1, 13), device=self.device, dtype=torch.float32)
            root_state[0, :3] = torch.tensor(pos, device=self.device, dtype=torch.float32)
            root_state[0, 3:7] = torch.tensor(quat, device=self.device, dtype=torch.float32)
            cube.write_root_state_to_sim(root_state)

        for _ in range(8):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)

        if self.cfg.overview and not self._overview_positioned and "overview" in self.scene.sensors:
            cam = self.scene.sensors["overview"]
            cam.set_world_poses_from_view(
                torch.tensor([EYE], device=self.device),
                torch.tensor([AIM], device=self.device),
            )
            self._overview_positioned = True

        self.sim.render()
        self._next_step_deadline = None
        self._update_task_evaluation()

    def step(self, action: torch.Tensor):
        t0 = time.perf_counter()
        if self.cfg.realtime:
            if self._next_step_deadline is None or (t0 - self._next_step_deadline) > self.step_dt:
                self._next_step_deadline = t0 + self.step_dt
            else:
                self._next_step_deadline += self.step_dt
        out = super().step(action)
        if self.cfg.realtime and self._next_step_deadline is not None:
            remaining = self._next_step_deadline - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)
            elif -remaining > self.step_dt * 2.0:
                self._next_step_deadline = time.perf_counter()
        return out

    def get_cube_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return world poses ``{color: (pos_xyz, quat_wxyz)}`` for all three cubes."""
        poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for color, cube in self.cubes.items():
            pos = cube.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
            quat = cube.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
            poses[color] = (pos, quat)
        return poses

    def _get_observations(self):
        q = self.robot.data.joint_pos[0]
        state = torch.cat((q[self.arm], q[self.gripper], self.tcp, self.wrist_q))
        table_rgb = self.scene.sensors["table_cam"].data.output["rgb"][..., :3]
        wrist_rgb = self.scene.sensors["wrist_cam"].data.output["rgb"][..., :3]
        return {
            "policy": {
                "state": state[None],
                "table_rgb": table_rgb.float() / 255.0,
                "wrist_rgb": wrist_rgb.float() / 255.0,
                "goal_order": self._goal_order_tensor,
            }
        }


def create_rgb_stack_env(cfg: RgbStackCfg | None = None, render_mode=None, **kwargs) -> RgbStackEnv:
    """Create the PhysX stacking environment with optional wall-clock pacing."""
    return RgbStackEnv(cfg, render_mode=render_mode, **kwargs)
