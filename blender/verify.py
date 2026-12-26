"""Reopen both deliverables, compare metric transforms and check for task residue."""

import os
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Quaternion, Vector
from pxr import Sdf, Usd, UsdGeom, UsdUtils

root = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(root))
from isaac.workcell import geometry as g  # noqa: E402
from isaac.workcell import t_stand  # noqa: E402

s = bpy.context.scene
assert len(bpy.data.scenes) == 1 and s.frame_start == s.frame_end == 1
assert not bpy.data.actions and not bpy.data.shape_keys and not s.timeline_markers
assert not bpy.data.libraries and not bpy.utils.blend_paths()
assert len(bpy.data.objects) == len(s.objects)
assert not bpy.data.collections["05 • Objects"].all_objects
assert not any(o.hide_render or o.type == "CURVE" for o in s.objects)
assert s.camera.name == "Overview"
assert set(o.name for o in s.objects if o.type == "CAMERA") == {"Overview", "D435 RGB"}


def near(a, b, tolerance=2e-6):
    np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)


table = s.objects["Workcell table"]
near(table.dimensions, g.TABLE_SIZE)
near(table.location, g.TABLE_CENTER)
near(s.cursor.location, (*g.TABLE_CENTER[:2], 0))
assert s.render.resolution_x == g.OVERVIEW_SIZE[0]
assert s.render.resolution_y == g.OVERVIEW_SIZE[1]
oak = next(n for n in table.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
assert oak.image.packed_file and oak.image.packed_file.size > 0
assert all(item.filepath == "//oak.png" for item in oak.image.packed_files)
mount = {o.name for o in s.objects if o.name.startswith("Mount_")}
assert {"Mount_Shoe", "Mount_Mast", "Mount_UpperTube", "Mount_Saddle", "Mount_Pivot"} <= mount
near(s.objects["Mount_Mast"].location.xy, g.MAST_XY)
near(s.objects["Mount_Pivot"].location, g.HEAD_CENTER)
shoe = s.objects["Mount_Shoe"]
near(shoe.location.y, g.TABLE_CENTER[1])
near(shoe.location.z + shoe.dimensions.z / 2, -g.TABLE_SIZE[2])
# Aside from the fixing plate below the desk, no bracket part enters its footprint.
for name in mount:
    part = s.objects[name]
    xyz = np.array([part.matrix_world @ Vector(corner) for corner in part.bound_box])
    assert xyz[:, 0].min() > g.FRONT_EDGE or xyz[:, 2].max() <= -g.TABLE_SIZE[2] + 1e-6, name
floor = s.objects["Workshop floor"]
floor_z = floor.location.z + floor.dimensions.z / 2
near(floor_z, t_stand.GROUND_Z)
near(table.location.z + table.dimensions.z / 2 - floor_z, 0.90)
legs = {obj.name for obj in s.objects if obj.name.startswith("TableLeg")}
assert len(legs) == 4 and legs == set(g.LEG_CENTERS)
for name in legs:
    leg = s.objects[name]
    near(leg.location, g.LEG_CENTERS[name])
    near(leg.dimensions, g.LEG_SIZE)
    near(leg.location.z - leg.dimensions.z / 2, floor_z)
    near(leg.location.z + leg.dimensions.z / 2, table.location.z - table.dimensions.z / 2)
    near(leg.active_material.diffuse_color[:3], g.LEG_WHITE)
    near(
        leg.active_material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value[:3],
        g.LEG_WHITE,
    )
assert not any(o.name.startswith(("Pedestal", "StandBase")) for o in s.objects)
tube = s.objects["WeldedTube"]
upright = np.array([tube.matrix_world @ v.co for v in tube.data.vertices])
near(upright[:, 2].min(), floor_z)
near(upright[:, 2].max(), t_stand.CROSSBAR_Z + t_stand.TUBE_RADIUS)
foot = upright[np.isclose(upright[:, 2], floor_z), :2]
near(foot.mean(axis=0), (0, 0))
near(s.objects["base_link"].matrix_world.translation, t_stand.LEFT_MOUNT_POS)
cam = s.objects["D435 RGB"]
near(cam.matrix_world.translation, g.CAMERA_POSITION)
near(
    cam.matrix_world.to_3x3() @ Vector((0, 0, -1)),
    Quaternion(g.CAMERA_ROS_WXYZ).normalized() @ Vector((0, 0, 1)),
)
near(cam.data.lens, g.CAMERA_FOCAL_MM)
assert tuple(cam["image_size"]) == g.CAMERA_SIZE
near(cam.data.sensor_width, g.CAMERA_APERTURE_MM)
assert s.objects["D435 housing"].active_material.node_tree.nodes.get("Principled BSDF")
stand = Usd.Stage.Open(str(t_stand.STAND_USD))
stand_names = set()
for prim in stand.Traverse():
    if prim.IsA(UsdGeom.Mesh):
        stand_names.add(prim.GetName())
        part = s.objects[prim.GetName()]
        points = np.array([v.co[:] for v in part.data.vertices])
        mat = np.array(part.matrix_world)
        near(points @ mat[:3, :3].T + mat[:3, 3], UsdGeom.Mesh(prim).GetPointsAttr().Get())
assert {"WeldedTube", "UR5Flange", "SupplyLead", "FreeFlange"} <= stand_names
cad = [o for o in s.objects if o.type == "MESH" and o.name.endswith(" • CAD")]
assert len(cad) == 16
pads = []
tips = []
for side, sign in (("left", 1), ("right", -1)):
    finger = s.objects[side + "_inner_finger"]
    pad = s.objects[f"{finger.name} • Pad"]
    assert pad.parent == finger
    pads.append(pad)
    # Measure the inward contact face of each factory pad in the finger frame.
    points = np.array([pad.matrix_local @ v.co for v in pad.data.vertices])
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    center[1] = sign * (sign * points[:, 1]).min()
    near(center, (g.PAD_X, sign * g.PAD_Y, 0), 5e-6)
    tips.append(finger.matrix_world @ Vector(center))
    for corner in pad.bound_box:
        u, v, depth = world_to_camera_view(s, cam, pad.matrix_world @ Vector(corner))
        assert 0.025 < u < 0.975 and 0.025 < v < 0.975 and depth > 0, (pad.name, u, v)
near((tips[0] - tips[1]).length, 2 * g.PAD_Y, 1e-5)
near((tips[0] + tips[1]) / 2, g.HOME_TCP, 0.0002)
lowest_z = min((pad.matrix_world @ v.co).z for pad in pads for v in pad.data.vertices)
assert lowest_z > table.location.z + table.dimensions.z / 2
print(f"Lowest pad point above the tabletop at Home: {lowest_z * 1000:.2f} mm")
# Account for every visible mesh, including four table legs and two studio backdrops.
meshes = {o.name for o in s.objects if o.type == "MESH"}
expected = stand_names | mount | legs | {o.name for o in cad}
expected |= {"D435 housing", "Workcell table", "Workshop floor", "Studio backdrop", "Side backdrop"}
expected |= {pad.name for pad in pads}
assert meshes == expected, meshes ^ expected

usd_dir = Path(os.environ.get("WORKCELL_USD_DIR", root / "isaac")).resolve()
path = str(usd_dir / "UR5-Empty.usdc")
usd = Usd.Stage.Open(path)
bench_path = str(usd_dir / "Workbench.usdc")
bench = Usd.Stage.Open(bench_path)
for file in (path, bench_path):
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(file))
    assert len(layers) == 1 and not unresolved
    assert [Path(asset).resolve() for asset in assets] == [usd_dir / "textures/oak.png"]
assert bench.GetDefaultPrim().GetName() == "Bench"
assert sum(p.IsA(UsdGeom.Mesh) for p in bench.Traverse()) == len(mount) + len(legs) + 1
assert usd.GetDefaultPrim().GetName() == "World" and not usd.GetPrimAtPath("/World/Objects").GetAllChildren()
assert UsdGeom.GetStageMetersPerUnit(usd) == 1 and UsdGeom.GetStageUpAxis(usd) == "Z"
assert len([p for p in usd.Traverse() if p.IsA(UsdGeom.Mesh)]) == len(meshes) - 2
cache = UsdGeom.XformCache()
frames = {p.GetName(): p for p in usd.Traverse() if p.IsA(UsdGeom.Xform)}
for obj in [o.parent for o in cad] + [cam, table, s.camera]:
    prim = frames[obj.name.replace(" ", "_")]
    near(np.array(cache.GetLocalToWorldTransform(prim)).T, np.array(obj.matrix_world))
for pad in pads:
    finger = frames[pad.parent.name]
    (mesh,) = [
        prim for prim in Usd.PrimRange(finger) if prim.IsA(UsdGeom.Mesh) and prim.GetName().endswith("_Pad")
    ]
    near(np.array(cache.GetLocalToWorldTransform(mesh)).T, np.array(pad.matrix_world))
    near(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), np.array([v.co for v in pad.data.vertices]))
for obj in [
    table,
    *(s.objects[name] for name in legs),
    s.objects["Mount_Shoe"],
    s.objects["Mount_Mast"],
    s.objects["Mount_Pivot"],
]:
    part = obj.name.replace(" ", "_")
    prim = bench.GetPrimAtPath("/Bench/" + part)
    near(np.array(cache.GetLocalToWorldTransform(prim)).T, np.array(obj.matrix_world))
    near(np.array(cache.GetLocalToWorldTransform(frames[part])).T, np.array(obj.matrix_world))
lens = UsdGeom.Camera.Get(usd, "/World/RealSenseD435/D435_RGB/D435_RGB")
near(lens.GetHorizontalApertureAttr().Get() / lens.GetVerticalApertureAttr().Get(), 16 / 9)
near(
    lens.GetFocalLengthAttr().Get() / lens.GetHorizontalApertureAttr().Get(),
    g.CAMERA_FOCAL_MM / g.CAMERA_APERTURE_MM,
)
print(
    f"OK: {len(meshes)} Blender meshes, {len(stand_names)} stand parts, 16 robot links, two factory pads, single upright, four white legs, 90 cm tabletop, front mount, 16:9 RGB and both USD layers."
)
