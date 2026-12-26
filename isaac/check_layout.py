"""Compare the static USD layout to the live workcell in Isaac's USD runtime."""

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from .workcell import geometry as g
from .workcell import t_stand as stand


def check_robot_dynamics(env):
    """Check PhysX's resolved link tensors and drives, including USD reference overrides."""
    robot = env.robot
    view = robot.root_physx_view
    links = robot.body_names
    masses = view.get_masses()[0].cpu().numpy()
    direction, magnitude = env.sim.get_physics_context().get_gravity()
    gravity = np.asarray(direction) * magnitude
    np.testing.assert_allclose(gravity, [0.0, 0.0, -9.81], atol=1e-5)
    np.testing.assert_array_equal(view.get_disable_gravities()[0].cpu().numpy(), 1)
    inertia = robot.data.default_inertia[0].cpu().numpy().reshape(-1, 3, 3)
    # The two long links run along X. The smallest principal moment lies on that axis.
    for name, moments in (
        ("upper_arm_link", (0.0151074, 0.13388578, 0.13388578)),
        ("forearm_link", (0.004095, 0.03121679, 0.03121679)),
    ):
        np.testing.assert_allclose(inertia[links.index(name)], np.diag(moments), atol=1e-6)
    tool_ids = [
        i
        for i, name in enumerate(links)
        if name == "robotiq_base_link" or name.startswith(("left_", "right_"))
    ]
    tool_mass = float(masses[tool_ids].sum())
    np.testing.assert_allclose(tool_mass, 0.846842, atol=1e-5)
    drives = [*env.arm, *env.gripper]
    effort = view.get_dof_max_forces()[0, drives].cpu().numpy()
    speed = view.get_dof_max_velocities()[0, drives].cpu().numpy()
    stiffness = view.get_dof_stiffnesses()[0, drives].cpu().numpy()
    damping = view.get_dof_dampings()[0, drives].cpu().numpy()
    gripper = env.cfg.scene.robot.actuators["gripper"]
    np.testing.assert_allclose(effort, [150, 150, 150, 28, 28, 28, 5], atol=1e-5)
    np.testing.assert_allclose(speed, np.deg2rad([180] * 6 + [130]), atol=1e-5)
    np.testing.assert_allclose(stiffness, [1200] * 3 + [600] * 3 + [gripper.stiffness], rtol=1e-5)
    np.testing.assert_allclose(damping, [70] * 3 + [35] * 3 + [gripper.damping], rtol=1e-5)
    return dict(
        gravity_m_s2=gravity.tolist(),
        gripper_mass_kg=tool_mass,
        drive_limits_nm=effort.tolist(),
        speed_limits_rad_s=speed.tolist(),
        stiffness_nm_rad=stiffness.tolist(),
        damping_nm_s_rad=damping.tolist(),
    )


def check_layout(env, path):
    stage = Usd.Stage.Open(str(path))
    if not stage or not stage.GetPrimAtPath("/World/Objects"):
        raise RuntimeError("Missing layout or Objects group")
    cache = UsdGeom.XformCache()
    names = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdGeom.Xform)}
    positions, angles = [], []
    for index, name in enumerate(env.robot.body_names):
        mat = np.array(cache.GetLocalToWorldTransform(names[name])).T
        live = env.robot.data.body_state_w[0, index, :7].cpu().numpy()
        positions.append(np.linalg.norm(mat[:3, 3] - live[:3]))
        offset = Rotation.from_matrix(mat[:3, :3]).inv() * Rotation.from_quat(np.roll(live[3:], -1))
        angles.append(offset.magnitude())
    # An idle physics step can introduce small deviations from nominal CAD Home.
    if len(positions) < 16 or max(positions) > 0.001 or max(angles) > 0.005:
        raise RuntimeError(f"Check body transforms: {env.robot.body_names}, {positions}, {angles}")
    static_cam = stage.GetPrimAtPath("/World/RealSenseD435/D435_RGB/D435_RGB")
    actual_cam = env.scene.stage.GetPrimAtPath(f"{env.scene.env_prim_paths[0]}/TableRealSenseD435/table_cam")
    a, b = (np.array(UsdGeom.XformCache().GetLocalToWorldTransform(p)) for p in (static_cam, actual_cam))
    np.testing.assert_allclose(a, b, atol=3e-5, rtol=0)
    # Check each lens by ratios. USD and Kit can use different physical units.
    for lens in (UsdGeom.Camera(static_cam), UsdGeom.Camera(actual_cam)):
        aperture = lens.GetHorizontalApertureAttr().Get()
        np.testing.assert_allclose(
            lens.GetFocalLengthAttr().Get() / aperture, g.CAMERA_FOCAL_MM / g.CAMERA_APERTURE_MM, atol=1e-5
        )
        np.testing.assert_allclose(
            aperture / lens.GetVerticalApertureAttr().Get(), g.CAMERA_SIZE[0] / g.CAMERA_SIZE[1], atol=1e-5
        )
    base = env.scene.env_prim_paths[0]
    live = env.scene.stage
    # The mesh and collision bounds must agree, including their top surfaces.
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], False, True)

    def box_at(scene, path):
        prim = scene.GetPrimAtPath(path)
        if not prim:
            raise RuntimeError(f"Missing part at {path}")
        return bounds.ComputeWorldBound(prim).ComputeAlignedBox()

    def collider(name):
        prim = live.GetPrimAtPath(f"{base}/{name}")
        if not prim or not any(
            p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            for p in Usd.PrimRange(prim)
        ):
            raise RuntimeError(f"Missing active collider for {name}")
        return bounds.ComputeWorldBound(prim).ComputeAlignedBox()

    floor_z = cache.GetLocalToWorldTransform(live.GetPrimAtPath("/World/GroundPlane")).ExtractTranslation()[2]
    np.testing.assert_allclose(floor_z, stand.GROUND_Z, atol=1e-5)
    np.testing.assert_allclose(box_at(stage, "/World/Workshop_floor").GetMax()[2], floor_z, atol=1e-5)
    for box in (
        box_at(stage, "/World/Workcell_table"),
        box_at(live, f"{base}/Workbench/Workcell_table"),
        collider("TableTop"),
    ):
        np.testing.assert_allclose(box.GetSize(), g.TABLE_SIZE, atol=1e-5)
        np.testing.assert_allclose(box.GetMidpoint(), g.TABLE_CENTER, atol=1e-5)
        height = box.GetMax()[2] - floor_z
        np.testing.assert_allclose(height, 0.90, atol=1e-5)
    for root in (stage.GetDefaultPrim(), live.GetPrimAtPath(base)):
        if any(p.GetName().startswith(("StandBase", "TStandBase", "Pedestal")) for p in Usd.PrimRange(root)):
            raise RuntimeError("Unwanted floor disk or pedestal")
    for root in (stage.GetDefaultPrim(), live.GetPrimAtPath(base), live.GetPrimAtPath(f"{base}/Workbench")):
        legs = {p.GetName() for p in root.GetChildren() if p.GetName().startswith("TableLeg")}
        if len(legs) != 4 or legs != set(g.LEG_CENTERS):
            raise RuntimeError(f"Unexpected table legs on {root.GetPath()}: {legs}")
    for name, center in g.LEG_CENTERS.items():
        for box in (
            box_at(stage, f"/World/{name}"),
            box_at(live, f"{base}/Workbench/{name}"),
            collider(name),
        ):
            np.testing.assert_allclose(box.GetSize(), g.LEG_SIZE, atol=1e-5)
            np.testing.assert_allclose(box.GetMidpoint(), center, atol=1e-5)
            np.testing.assert_allclose(box.GetMin()[2], floor_z, atol=1e-5)
            np.testing.assert_allclose(box.GetMax()[2], -g.TABLE_SIZE[2], atol=1e-5)
    pillar = collider("TStandPillar")
    tubes = (box_at(stage, "/World/TStand/WeldedTube"), box_at(live, f"{base}/TStand/WeldedTube"))
    for box in (pillar, *tubes):
        np.testing.assert_allclose(box.GetMin()[2], floor_z, atol=1e-5)
        np.testing.assert_allclose(tuple(box.GetMidpoint())[:2], (0, 0), atol=1e-5)
    for tube in tubes:
        np.testing.assert_allclose(tube.GetMax()[2], stand.CROSSBAR_Z + stand.TUBE_RADIUS, atol=1e-5)
    np.testing.assert_allclose(
        cache.GetLocalToWorldTransform(names["base_link"]).ExtractTranslation(),
        stand.LEFT_MOUNT_POS,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        pillar.GetSize(),
        (2 * stand.TUBE_RADIUS, 2 * stand.TUBE_RADIUS, stand.PILLAR_TOP - floor_z),
        atol=1e-5,
    )
    return dict(
        dynamics=check_robot_dynamics(env),
        table_m=g.TABLE_SIZE,
        table_height_m=float(height),
        floor_z_m=float(floor_z),
        table_legs=len(legs),
        leg_size_m=g.LEG_SIZE,
        pillar_bottom_m=pillar.GetMin()[2],
        crossbar_axis_above_floor_m=tubes[1].GetMax()[2] - stand.TUBE_RADIUS - floor_z,
        robot_mount_m=stand.LEFT_MOUNT_POS,
        camera_rgb_wh=g.CAMERA_SIZE,
        camera_pitch_deg=float(np.degrees(g.CAMERA_PITCH)),
        bodies=len(positions),
        max_origin_error_mm=float(max(positions) * 1000),
        max_angle_error_rad=float(max(angles)),
        camera_max_abs=float(abs(a - b).max()),
    )
