"""Tabletop, UR5 and table camera for the shared workcell."""

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .geometry import (
    ARM_HOME_DEG,
    ARM_JOINT_NAMES,
    CAMERA_APERTURE_MM,
    CAMERA_CLIP,
    CAMERA_FOCAL_MM,
    CAMERA_POSITION,
    CAMERA_ROS_WXYZ,
    CAMERA_SIZE,
    LEG_CENTERS,
    LEG_SIZE,
    TABLE_CENTER,
    TABLE_SIZE,
)
from .t_stand import (
    GROUND_Z,
    LEFT_MOUNT_POS,
    LEFT_MOUNT_ROT,
    PILLAR_TOP,
    STAND_USD,
    TUBE_RADIUS,
)

_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets"
_ROBOT_USD = _ASSET_DIR / "ur5_robotiq_2f_85.usda"
_REALSENSE_USD = _ASSET_DIR / "realsense_d435_visual.usda"
_TABLE_CAMERA_HOUSING = "{ENV_REGEX_NS}/TableRealSenseD435"


def _fixed_collider(name, position, shape, **geometry):
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=position),
        spawn=shape(
            **geometry,
            visible=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
    )


def _table_leg(name):
    return _fixed_collider(name, LEG_CENTERS[name], sim_utils.CuboidCfg, size=LEG_SIZE)


@configclass
class WorkcellSceneCfg(InteractiveSceneCfg):
    """A four-legged table at z=0 and a single UR5 on a separate upright."""

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(_ROBOT_USD),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=LEFT_MOUNT_POS,
            rot=LEFT_MOUNT_ROT,
            joint_pos={
                **{
                    name: math.radians(angle)
                    for name, angle in zip(ARM_JOINT_NAMES, ARM_HOME_DEG, strict=True)
                },
                "finger_joint": 0.0,
                ".*_(?:finger|knuckle).*_joint": 0.0,
            },
        ),
        actuators={
            # UR5 effort and speed limits match the URDF. PD gains are simulation tuning.
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(ARM_JOINT_NAMES),
                velocity_limit_sim=math.pi,
                effort_limit_sim={
                    "shoulder_pan_joint": 150.0,
                    "shoulder_lift_joint": 150.0,
                    "elbow_joint": 150.0,
                    "wrist_.*_joint": 28.0,
                },
                stiffness={
                    "shoulder_pan_joint": 1200.0,
                    "shoulder_lift_joint": 1200.0,
                    "elbow_joint": 1200.0,
                    "wrist_.*_joint": 600.0,
                },
                damping={
                    "shoulder_pan_joint": 70.0,
                    "shoulder_lift_joint": 70.0,
                    "elbow_joint": 70.0,
                    "wrist_.*_joint": 35.0,
                },
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint"],
                effort_limit_sim=5.0,
                velocity_limit_sim=math.radians(130.0),
                stiffness=100.0,
                damping=10.0,
            ),
        },
    )
    # The shared USD supplies the table and camera mount visuals. Use simple
    # kinematic colliders with the same extents, independent of edge bevels.
    table = _fixed_collider("TableTop", TABLE_CENTER, sim_utils.CuboidCfg, size=TABLE_SIZE)
    table_leg_front_left = _table_leg("TableLegFrontLeft")
    table_leg_front_right = _table_leg("TableLegFrontRight")
    table_leg_back_left = _table_leg("TableLegBackLeft")
    table_leg_back_right = _table_leg("TableLegBackRight")
    bench = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Workbench",
        spawn=sim_utils.UsdFileCfg(usd_path=str(Path(__file__).resolve().parents[1] / "Workbench.usdc")),
    )
    tstand = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TStand",
        spawn=sim_utils.UsdFileCfg(usd_path=str(STAND_USD)),
    )
    # The upright extends directly to the floor. The upper fixtures are visual only.
    tstand_pillar = _fixed_collider(
        "TStandPillar",
        (0.0, 0.0, (GROUND_Z + PILLAR_TOP) / 2),
        sim_utils.CylinderCfg,
        axis="Z",
        radius=TUBE_RADIUS,
        height=PILLAR_TOP - GROUND_Z,
    )
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, GROUND_Z)),
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=790.0),
    )
    table_realsense_model = AssetBaseCfg(
        prim_path=_TABLE_CAMERA_HOUSING,
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=CAMERA_POSITION,
            rot=CAMERA_ROS_WXYZ,
        ),
        spawn=sim_utils.UsdFileCfg(usd_path=str(_REALSENSE_USD)),
    )
    table_cam = CameraCfg(
        prim_path=f"{_TABLE_CAMERA_HOUSING}/table_cam",
        update_period=0.0,
        height=CAMERA_SIZE[1],
        width=CAMERA_SIZE[0],
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=CAMERA_FOCAL_MM,
            focus_distance=400.0,
            horizontal_aperture=CAMERA_APERTURE_MM,
            clipping_range=CAMERA_CLIP,
        ),
        offset=CameraCfg.OffsetCfg(convention="ros"),
    )
