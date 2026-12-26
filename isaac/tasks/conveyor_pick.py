"""Tabletop conveyor-belt dynamic grasping environment (pure PhysX 1:1 realtime).

Places a motorized conveyor belt across the oak tabletop (along the Y axis,
left -> right in Front D435) using PhysX's native ``PhysxSurfaceVelocityAPI``,
three 45 mm RGB cubes riding on the belt, animated visual belt slats, and a
high-contrast drop zone on the oak tabletop in front of the belt.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass
from pxr import Gf, PhysxSchema, UsdGeom

from .conveyor_pick_spec import (
    CONVEYOR_CENTER_X,
    CONVEYOR_CENTER_Y,
    CONVEYOR_HEIGHT,
    CONVEYOR_LENGTH_Y,
    CONVEYOR_RAIL_HEIGHT,
    CONVEYOR_RAIL_THICKNESS,
    CONVEYOR_ROLLER_RADIUS,
    CONVEYOR_SLAT_COUNT,
    CONVEYOR_SLAT_HEIGHT_Z,
    CONVEYOR_SLAT_THICKNESS_Y,
    CONVEYOR_SLAT_WIDTH_X,
    CONVEYOR_VISUAL_BELT_HEIGHT,
    CONVEYOR_WIDTH_X,
    CONVEYOR_Y_MAX,
    CONVEYOR_Y_MIN,
    DEFAULT_BELT_SPEED,
    DROP_ZONE_CENTER,
    DROP_ZONE_SIZE,
    compute_belt_slat_y_positions,
    is_cube_missed,
    is_in_drop_zone,
    is_on_belt,
    sample_conveyor_cube_poses,
    validate_belt_speed,
)
from .rgb_stack import RgbStackCfg, RgbStackEnv, RgbStackSceneCfg
from .rgb_stack_spec import CUBE_COLORS


def _kinematic_box_cfg(
    prim_name: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    color: tuple[float, float, float],
    *,
    roughness: float = 0.55,
    metallic: float = 0.0,
) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Conveyor{prim_name}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.001,
                rest_offset=0.0,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.6,
                dynamic_friction=0.5,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color,
                roughness=roughness,
                metallic=metallic,
            ),
        ),
    )


def _kinematic_roller_cfg(prim_name: str, y_pos: float) -> AssetBaseCfg:
    # Rotate cylinder (default Z axis) by 90 deg around Y so axis lies along X.
    # Collision is enabled so cubes exiting the belt roll physically over the roller.
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Conveyor{prim_name}",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(CONVEYOR_CENTER_X, y_pos, CONVEYOR_ROLLER_RADIUS),
            rot=(0.70710678, 0.0, 0.70710678, 0.0),
        ),
        spawn=sim_utils.CylinderCfg(
            radius=CONVEYOR_ROLLER_RADIUS,
            height=CONVEYOR_WIDTH_X + CONVEYOR_RAIL_THICKNESS * 1.4,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.001,
                rest_offset=0.0,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.4,
                dynamic_friction=0.3,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.68, 0.71, 0.75),
                roughness=0.28,
                metallic=0.75,
            ),
        ),
    )


@configclass
class ConveyorPickSceneCfg(RgbStackSceneCfg):
    """UR5 workcell augmented with a tabletop conveyor belt and front drop zone."""

    # Invisible kinematic belt collider (top exactly at z = CONVEYOR_HEIGHT = 36.0 mm)
    # with PhysxSurfaceVelocityAPI applied at runtime.
    conveyor_belt = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/ConveyorBeltDeck",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(CONVEYOR_CENTER_X, CONVEYOR_CENTER_Y, CONVEYOR_HEIGHT / 2.0),
        ),
        spawn=sim_utils.CuboidCfg(
            size=(CONVEYOR_WIDTH_X, CONVEYOR_LENGTH_Y, CONVEYOR_HEIGHT),
            visible=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.8,
                dynamic_friction=1.5,
                restitution=0.0,
                friction_combine_mode="max",
                restitution_combine_mode="min",
            ),
        ),
    )

    # Visual-only dark rubber belt recessed 0.5 mm below the collider top so the
    # 0.4 mm yellow slats sit cleanly on top of the belt while staying 0.1 mm below
    # the PhysX contact plane (zero z-fighting and zero cube-slat clipping).
    conveyor_belt_visual = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/ConveyorBeltVisual",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(CONVEYOR_CENTER_X, CONVEYOR_CENTER_Y, CONVEYOR_VISUAL_BELT_HEIGHT / 2.0),
        ),
        spawn=sim_utils.CuboidCfg(
            size=(CONVEYOR_WIDTH_X, CONVEYOR_LENGTH_Y, CONVEYOR_VISUAL_BELT_HEIGHT),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.13, 0.15, 0.18),
                roughness=0.78,
                metallic=0.05,
            ),
        ),
    )

    # Low brushed-aluminum side rails with collision enabled (4 mm below belt surface -> zero gripper snag).
    conveyor_rail_back = _kinematic_box_cfg(
        "RailBack",
        (
            CONVEYOR_CENTER_X - CONVEYOR_WIDTH_X / 2.0 - CONVEYOR_RAIL_THICKNESS / 2.0,
            CONVEYOR_CENTER_Y,
            CONVEYOR_RAIL_HEIGHT / 2.0,
        ),
        (CONVEYOR_RAIL_THICKNESS, CONVEYOR_LENGTH_Y + 0.024, CONVEYOR_RAIL_HEIGHT),
        (0.74, 0.77, 0.80),
        roughness=0.30,
        metallic=0.72,
    )
    conveyor_rail_front = _kinematic_box_cfg(
        "RailFront",
        (
            CONVEYOR_CENTER_X + CONVEYOR_WIDTH_X / 2.0 + CONVEYOR_RAIL_THICKNESS / 2.0,
            CONVEYOR_CENTER_Y,
            CONVEYOR_RAIL_HEIGHT / 2.0,
        ),
        (CONVEYOR_RAIL_THICKNESS, CONVEYOR_LENGTH_Y + 0.024, CONVEYOR_RAIL_HEIGHT),
        (0.74, 0.77, 0.80),
        roughness=0.30,
        metallic=0.72,
    )

    # End rollers at entry (-Y) and exit (+Y) with collision enabled so exiting cubes roll off cleanly.
    conveyor_roller_left = _kinematic_roller_cfg("RollerLeft", CONVEYOR_Y_MIN)
    conveyor_roller_right = _kinematic_roller_cfg("RollerRight", CONVEYOR_Y_MAX)

    # Front tabletop Drop Zone: ultra-thin (0.25 mm) visual decal mat flush on oak
    # tabletop so placed cubes rest directly on z = 0 without visible sinking.
    drop_zone_border = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/DropZoneBorder",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(DROP_ZONE_CENTER[0], DROP_ZONE_CENTER[1], 0.00010),
        ),
        spawn=sim_utils.CuboidCfg(
            size=(DROP_ZONE_SIZE[0], DROP_ZONE_SIZE[1], 0.00020),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.08, 0.72, 0.42),
                roughness=0.45,
                metallic=0.0,
            ),
        ),
    )
    drop_zone_inner = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/DropZoneInner",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(DROP_ZONE_CENTER[0], DROP_ZONE_CENTER[1], 0.00015),
        ),
        spawn=sim_utils.CuboidCfg(
            size=(DROP_ZONE_SIZE[0] - 0.016, DROP_ZONE_SIZE[1] - 0.016, 0.00020),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.14, 0.22, 0.26),
                roughness=0.65,
                metallic=0.0,
            ),
        ),
    )


@configclass
class ConveyorPickCfg(RgbStackCfg):
    """Configuration for the pure-PhysX 1:1 realtime conveyor-belt grasping scene."""

    scene: ConveyorPickSceneCfg = ConveyorPickSceneCfg(num_envs=1, env_spacing=1.5)
    belt_speed: float = DEFAULT_BELT_SPEED  # m/s along +Y (negative = -Y)
    belt_auto_start: bool = False  # False: arm belt on reset, engage when RUA command starts
    belt_loop: bool = False  # False: one-pass window (falling off belt end counts as missed)
    belt_height: float = CONVEYOR_HEIGHT

    def __post_init__(self):
        super().__post_init__()
        self.belt_speed = validate_belt_speed(self.belt_speed)


class ConveyorPickEnv(RgbStackEnv):
    """UR5 workcell with a running PhysX conveyor belt, 3 RGB cubes, and a drop zone."""

    cfg: ConveyorPickCfg

    def __init__(self, cfg: ConveyorPickCfg | None = None, render_mode=None, **kwargs):
        cfg = ConveyorPickCfg() if cfg is None else cfg
        self._belt_speed: float = validate_belt_speed(cfg.belt_speed)
        self._belt_running: bool = bool(cfg.belt_auto_start)
        self._belt_travel_m: float = 0.0
        self._belt_surface_vel_attr = None
        self._belt_surface_en_attr = None
        self._slats_carrier_op = None
        self._slat_spacing_y: float = CONVEYOR_LENGTH_Y / float(CONVEYOR_SLAT_COUNT)
        self._belt_prim_path: str = ""
        super().__init__(cfg, render_mode, **kwargs)

    @property
    def belt_cube_top_z(self) -> float:
        return float(self.cfg.belt_height) + float(self.cfg.cube_size)

    @property
    def belt_speed(self) -> float:
        return self._belt_speed

    @property
    def belt_running(self) -> bool:
        return self._belt_running

    def _setup_scene(self):
        super()._setup_scene()
        base, stage = self.scene.env_prim_paths[0], self.scene.stage
        self._belt_prim_path = f"{base}/ConveyorBeltDeck"
        belt_prim = stage.GetPrimAtPath(self._belt_prim_path)
        if not belt_prim.IsValid():
            raise RuntimeError(f"Conveyor belt prim not found at {self._belt_prim_path}")

        # Enable native PhysX surface velocity on the kinematic belt collider.
        sv_api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(belt_prim)
        self._belt_surface_en_attr = sv_api.CreateSurfaceVelocityEnabledAttr(True)
        sv_api.CreateSurfaceVelocityLocalSpaceAttr(False)
        self._belt_surface_vel_attr = sv_api.CreateSurfaceVelocityAttr(Gf.Vec3f(0.0, 0.0, 0.0))

        # Create visual-only moving slats under ONE parent Xform so animating all
        # slats requires only a single USD transform write per tick (preserving 1.00x RT).
        slats_root = f"{base}/ConveyorSlats"
        slats_xf = UsdGeom.Xform.Define(stage, slats_root)
        self._slats_carrier_op = slats_xf.AddTranslateOp()
        self._slats_carrier_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))

        slat_cfg = sim_utils.CuboidCfg(
            size=(CONVEYOR_SLAT_WIDTH_X, CONVEYOR_SLAT_THICKNESS_Y, CONVEYOR_SLAT_HEIGHT_Z),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.82, 0.68, 0.16),
                roughness=0.50,
                metallic=0.05,
            ),
        )
        self._slat_spacing_y = CONVEYOR_LENGTH_Y / float(CONVEYOR_SLAT_COUNT)
        init_ys = compute_belt_slat_y_positions(self._slat_spacing_y * 0.5, count=CONVEYOR_SLAT_COUNT)
        # Visual belt top is 35.5 mm; slat (0.4 mm thick) spans [35.5, 35.9] mm,
        # sitting 0.1 mm strictly below the 36.0 mm PhysX belt contact plane.
        slat_z = CONVEYOR_VISUAL_BELT_HEIGHT + CONVEYOR_SLAT_HEIGHT_Z * 0.5
        for idx, y_val in enumerate(init_ys):
            prim_path = f"{slats_root}/slat_{idx:02d}"
            slat_cfg.func(prim_path, slat_cfg, translation=(CONVEYOR_CENTER_X, y_val, slat_z))

        self._apply_belt_velocity()

    def _apply_belt_velocity(self) -> None:
        if self._belt_surface_vel_attr is None or self._belt_surface_en_attr is None:
            return
        active_v = self._belt_speed if self._belt_running else 0.0
        self._belt_surface_en_attr.Set(bool(self._belt_running and abs(active_v) > 1e-6))
        self._belt_surface_vel_attr.Set(Gf.Vec3f(0.0, float(active_v), 0.0))

    def _update_visual_slats(self) -> None:
        if self._slats_carrier_op is None:
            return
        # Periodic shift within [-spacing/2, +spacing/2) keeps all slats strictly inside
        # [CONVEYOR_Y_MIN, CONVEYOR_Y_MAX] with a single USD op update per frame.
        half = self._slat_spacing_y * 0.5
        dy = (self._belt_travel_m % self._slat_spacing_y) - half
        self._slats_carrier_op.Set(Gf.Vec3d(0.0, float(dy), 0.0))

    def set_belt_running(self, running: bool) -> None:
        self._belt_running = bool(running)
        self._apply_belt_velocity()

    def set_belt_speed(self, speed: float) -> None:
        self._belt_speed = validate_belt_speed(speed)
        self._apply_belt_velocity()

    def get_conveyor_state(self) -> dict[str, object]:
        return {
            "running": bool(self._belt_running),
            "speed_mps": round(float(self._belt_speed), 4),
            "belt_height_m": round(float(self.cfg.belt_height), 4),
            "belt_cube_top_z_m": round(float(self.belt_cube_top_z), 4),
            "belt_y_range": [CONVEYOR_Y_MIN, CONVEYOR_Y_MAX],
            "drop_zone_center": list(DROP_ZONE_CENTER),
            "drop_zone_size": list(DROP_ZONE_SIZE),
            "loop": bool(self.cfg.belt_loop),
            "travel_m": round(float(self._belt_travel_m), 4),
        }

    def _reset_idx(self, env_ids):
        # Pause belt while settling initial cube poses on the belt deck.
        prev_running = self._belt_running
        options = self._pending_reset_options
        if "belt_speed" in options and options["belt_speed"] is not None:
            self._belt_speed = validate_belt_speed(options["belt_speed"])
        target_running = bool(options.get("belt_running", self.cfg.belt_auto_start))

        self._belt_running = False
        self._apply_belt_velocity()
        self._belt_travel_m = 0.0
        self._update_visual_slats()

        # Override cube placement by injecting conveyor poses unless explicit poses given.
        if "cube_poses" not in options:
            randomize_cubes = bool(options.get("randomize_cubes", self.cfg.randomize_cubes))
            conveyor_poses = sample_conveyor_cube_poses(
                self._rng,
                randomize=randomize_cubes,
                belt_speed=self._belt_speed,
                cube_size=self.cfg.cube_size,
                belt_height=self.cfg.belt_height,
            )
            self._pending_reset_options = {**options, "cube_poses": conveyor_poses}

        try:
            super()._reset_idx(env_ids)
        finally:
            self._belt_running = target_running if target_running is not None else prev_running
            self._apply_belt_velocity()
            self._update_conveyor_extras()

    def _maybe_loop_cubes(self) -> None:
        if not self.cfg.belt_loop or not self._belt_running or abs(self._belt_speed) < 1e-6:
            return
        z_reset = self.cfg.belt_height + self.cfg.cube_size / 2.0 + 0.001
        for cube in self.cubes.values():
            pos = cube.data.root_pos_w[0].detach().cpu().numpy()
            if (
                self._belt_speed > 0.0
                and pos[1] > CONVEYOR_Y_MAX + 0.02
                and pos[2] < self.cfg.belt_height + 0.05
            ):
                root_state = torch.zeros((1, 13), device=self.device, dtype=torch.float32)
                root_state[0, :3] = torch.tensor(
                    [CONVEYOR_CENTER_X, CONVEYOR_Y_MIN + 0.04, z_reset],
                    device=self.device,
                    dtype=torch.float32,
                )
                root_state[0, 3:7] = torch.tensor(
                    [1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32
                )
                cube.write_root_state_to_sim(root_state)
            elif (
                self._belt_speed < 0.0
                and pos[1] < CONVEYOR_Y_MIN - 0.02
                and pos[2] < self.cfg.belt_height + 0.05
            ):
                root_state = torch.zeros((1, 13), device=self.device, dtype=torch.float32)
                root_state[0, :3] = torch.tensor(
                    [CONVEYOR_CENTER_X, CONVEYOR_Y_MAX - 0.04, z_reset],
                    device=self.device,
                    dtype=torch.float32,
                )
                root_state[0, 3:7] = torch.tensor(
                    [1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32
                )
                cube.write_root_state_to_sim(root_state)

    def _update_conveyor_extras(self) -> None:
        poses = self.get_cube_poses()
        cube_status = {}
        for color in CUBE_COLORS:
            pos, quat = poses[color]
            in_dz = is_in_drop_zone(
                pos, quat, cube_size=self.cfg.cube_size, ground_height=self.cfg.ground_height
            )
            on_b = is_on_belt(pos, cube_size=self.cfg.cube_size, belt_height=self.cfg.belt_height)
            missed = is_cube_missed(
                pos,
                belt_speed=self._belt_speed,
                held=False,
                in_drop_zone=in_dz,
                cube_size=self.cfg.cube_size,
                belt_height=self.cfg.belt_height,
            )
            cube_status[color] = {
                "pos": [round(float(v), 4) for v in pos],
                "on_belt": on_b,
                "in_drop_zone": in_dz,
                "missed": missed,
            }
        self.extras["conveyor"] = {
            **self.get_conveyor_state(),
            "cubes": cube_status,
        }

    def step(self, action: torch.Tensor):
        if self._belt_running and abs(self._belt_speed) > 1e-6:
            self._belt_travel_m += self._belt_speed * self.step_dt
            self._update_visual_slats()
        out = super().step(action)
        self._maybe_loop_cubes()
        self._update_conveyor_extras()
        return out
