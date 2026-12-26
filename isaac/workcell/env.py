"""Empty UR5 workcell with PhysX dynamics and a front RGB camera."""

import gymnasium as gym
import torch
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import PhysxCfg, PinholeCameraCfg, RenderCfg, SimulationCfg
from isaaclab.utils import configclass
from pxr import UsdGeom, UsdLux

from .cartesian import CartesianControl
from .geometry import AIM, CAMERA_SIZE, EYE, OVERVIEW_SIZE
from .scene import WorkcellSceneCfg


@configclass
class WorkcellEnvCfg(DirectRLEnvCfg):
    """Single-arm preview configuration at 120 Hz physics and 30 Hz control."""

    scene: WorkcellSceneCfg = WorkcellSceneCfg(num_envs=1, env_spacing=1.5)
    viewer: ViewerCfg = ViewerCfg(eye=EYE, lookat=AIM)
    ui_window_class_type = None
    overview: bool = False
    decimation: int = 4
    episode_length_s: float = 240.0
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(7,))
    observation_space = {
        "state": 14,
        "table_rgb": [CAMERA_SIZE[1], CAMERA_SIZE[0], 3],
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
    )


class WorkcellEnv(CartesianControl, DirectRLEnv):
    """A reusable empty workcell with relative Cartesian and gripper control."""

    def __init__(self, cfg: WorkcellEnvCfg, render_mode=None, **kwargs):
        if cfg.scene.num_envs != 1:
            raise ValueError("Cartesian control requires one workcell per process.")
        super().__init__(cfg, render_mode, **kwargs)
        self._init_cartesian_control()

    def _setup_scene(self):
        base, stage = self.scene.env_prim_paths[0], self.scene.stage
        key = UsdLux.DistantLight.Define(stage, f"{base}/Key")
        key.CreateIntensityAttr(1700.0)
        key.CreateAngleAttr(12.0)
        key.AddRotateXYZOp().Set((32.0, 22.0, 0.0))
        UsdGeom.Xform.Define(stage, f"{base}/Objects")
        self.robot = self.scene.articulations["robot"]
        self.add_objects(f"{base}/Objects")
        if self.cfg.overview:
            self.scene.sensors["overview"] = Camera(
                CameraCfg(
                    prim_path=f"{base}/Overview",
                    width=OVERVIEW_SIZE[0],
                    height=OVERVIEW_SIZE[1],
                    data_types=["rgb"],
                    spawn=PinholeCameraCfg(focal_length=24.0, clipping_range=(0.02, 6.0)),
                )
            )

    def add_objects(self, objects_path):
        """Override to register workpieces under the empty Objects group."""

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        q = self.robot.data.default_joint_pos
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)
        # Refresh link poses and the RGB image at Home before the first observation.
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.physics_dt)
        self.sim.render()

    def _get_dones(self):
        timeout = self.episode_length_buf >= self.max_episode_length
        return torch.zeros_like(timeout), timeout

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_observations(self):
        q = self.robot.data.joint_pos[0]
        state = torch.cat((q[self.arm], q[self.gripper], self.tcp, self.wrist_q))
        rgb = self.scene.sensors["table_cam"].data.output["rgb"][..., :3]
        return {"policy": {"state": state[None], "table_rgb": rgb.float() / 255.0}}
