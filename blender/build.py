"""Build the unanimated, empty, metric UR5 workcell from the shared CAD."""

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from pxr import Gf, Usd, UsdGeom, UsdLux

project = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(project))
sys.path.insert(0, str(project / "blender"))
# Blender runs scripts outside the package. Add both import roots above first.
from bench import make_bench  # noqa: E402
from pack_usd import pack  # noqa: E402

from isaac.workcell import geometry as g  # noqa: E402
from isaac.workcell.t_stand import GROUND_Z, LEFT_MOUNT_POS, LEFT_MOUNT_ROT, STAND_USD  # noqa: E402

root = Path(os.environ["WORKCELL_OUT"])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.name = "DuplexRUA • UR5 workcell"
bpy.context.preferences.filepaths.save_version = 0
fps = 24
scene.frame_start, scene.frame_end, scene.render.fps = 1, 1, fps
scene.render.engine = "CYCLES"
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 2
scene.cycles.device = "CPU"
scene.render.use_persistent_data = True
scene.render.image_settings.compression = 15
scene.render.film_transparent = False
scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.fps_base = 1.0
scene.eevee.taa_render_samples = 24
scene.render.resolution_x, scene.render.resolution_y = g.OVERVIEW_SIZE
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.use_stamp_filename = False
scene.render.image_settings.color_mode = "RGB"
scene.view_settings.view_transform = "AgX"
scene.view_settings.exposure = -0.66
scene.world = bpy.data.worlds.new("Workshop atmosphere")

scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.40, 0.50, 0.66, 1)
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.55


def material(name, color, metal=0, rough=0.36, emission=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    node = mat.node_tree.nodes.get("Principled BSDF")
    node.inputs["Base Color"].default_value = (*color, 1)
    node.inputs["Metallic"].default_value = metal
    node.inputs["Roughness"].default_value = rough
    node.inputs["Emission Color"].default_value = (*color, 1)
    node.inputs["Emission Strength"].default_value = emission
    return mat


floor = material("Midnight floor", (0.021, 0.036, 0.061), 0.1)
backdrop = material("Dark slate walls", (0.019, 0.033, 0.060), 0, 0.94, 0.21)
blue = material("Robotiq blue", (0.014, 0.247, 0.75), 0.24)
green = material("Robotiq green", (0.018, 0.52, 0.29), 0.24)


def finish(obj, name, mat, bevel=0):
    obj.name = name
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("Machined edges", "BEVEL")
        mod.width, mod.segments = bevel, 3
        obj.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
    return obj


def box(name, loc, size, mat, bevel=0.001):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    obj = bpy.context.object
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(obj, name, mat, bevel)


def collection(name):
    group = bpy.data.collections.new(name)
    scene.collection.children.link(group)
    return group


def put(obj, group):
    for old in list(obj.users_collection):
        old.objects.unlink(obj)
    group.objects.link(obj)
    return obj


def import_model(path, group, pose):
    before = set(scene.objects)
    status = bpy.ops.wm.usd_import(
        filepath=str(path),
        set_frame_range=False,
        create_collection=False,
        import_materials=True,
        import_usd_preview=True,
        create_world_material=False,
        merge_parent_xform=False,
    )
    if status != {"FINISHED"}:
        raise RuntimeError(path)
    added = set(scene.objects) - before
    for part in added:
        if part.parent not in added:
            part.matrix_world = pose @ part.matrix_world
        put(part, group)
    bpy.context.view_layer.update()
    return added


def camera(name, group, pose, focal, aperture, clip):
    data = bpy.data.cameras.new(name)
    obj = bpy.data.objects.new(name, data)
    group.objects.link(obj)
    obj.matrix_world = pose
    data.clip_start, data.clip_end = clip
    data.display_size = 0.04
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = aperture
    data.lens = focal
    return obj


scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0
scene.cursor.location = (*g.TABLE_CENTER[:2], 0.0)
rig = collection("01 • Table and T-stand")
table_cam = collection("04 • RealSense D435")
objects = collection("05 • Objects")
studio = collection("06 • Studio")
put(box("Workshop floor", (0, 0, GROUND_Z - 0.01), (200, 200, 0.02), floor, 0), studio)
put(box("Studio backdrop", (0, 21, 4), (50, 0.1, 11), backdrop, 0), studio)
put(box("Side backdrop", (-21, 0, 4), (0.1, 50, 11), backdrop, 0), studio)
bench = make_bench(root, rig, table_cam, put, box, material)
stand = import_model(STAND_USD, rig, Matrix.Identity(4))
assert {"WeldedTube", "UR5Flange", "FreeFlange"} <= {o.name for o in stand}
assert not any(o.name == "StandBase" for o in stand), "Rebuild the stand without a floor disk"

# The ROS housing uses +Z forward, the Blender camera uses -Z forward and +Y up.
cam_pose = Matrix.LocRotScale(g.CAMERA_POSITION, Quaternion(g.CAMERA_ROS_WXYZ).normalized(), None)
housing = import_model(project / "assets/realsense_d435_visual.usda", table_cam, cam_pose)
shell = material("RealSense • silver shell", (0.70, 0.74, 0.79), 0.26, 0.33)
assert any(part.type == "MESH" for part in housing)
for part in housing:
    if part.type == "MESH":
        part.name = "D435 housing"
        part.data.materials.clear()
        part.data.materials.append(shell)
d435 = camera(
    "D435 RGB",
    table_cam,
    cam_pose @ Matrix.Rotation(math.pi, 4, "X"),
    g.CAMERA_FOCAL_MM,
    g.CAMERA_APERTURE_MM,
    g.CAMERA_CLIP,
)
d435.parent = scene.objects["RealSenseD435"]
d435.matrix_basis = Matrix.Rotation(math.pi, 4, "X")
d435["image_size"] = list(g.CAMERA_SIZE)
d435.data.sensor_height = g.CAMERA_APERTURE_MM * g.CAMERA_SIZE[1] / g.CAMERA_SIZE[0]


# Reproduce the CAD material groups with native Blender materials.
ur_cap = material("UR • blue cap", (0.24, 0.56, 0.84), 0.15, 0.28)
ur_cast = material("UR • cast aluminum", (0.34, 0.37, 0.40), 0.57, 0.355)
ur_body = material("UR • satin tube", (0.68, 0.70, 0.74), 0.38, 0.34)
ur_ring = material("UR • black seals", (0.025, 0.031, 0.041), 0.33, 0.34)
ur_steel = material("UR • fasteners", (0.60, 0.625, 0.65), 0.74, 0.29)
gripper = material("Robotiq • satin black", (0.021, 0.024, 0.031), 0.39, 0.34)
white = material("Robotiq • white", (0.85, 0.89, 0.95), 0.08, 0.36)
rubber = material("Robotiq • rubber", (0.007, 0.009, 0.013), 0, 0.48)
polished = material("Robotiq • pins", (0.56, 0.59, 0.65), 0.68, 0.24)


def cad_material(name):
    if name.startswith("blau"):
        return ur_cap
    if name.startswith("Rohr"):
        return ur_body
    if name.startswith("Scheibe"):
        return ur_ring
    if name.startswith(("verbindung", "subset")):
        return ur_cast
    if name.startswith("SWMaterial"):
        return ur_steel
    if name in ("Periwinkle_Gray", "Celeste", "Mystic", "Silver_Rust", "Stack", "Dawn", "Nobel"):
        return polished
    if name in ("Gallery", "White"):
        return white
    if name == "Rangoon_Green":
        return rubber
    if name == "Blue_Ribbon":
        return blue
    if name == "Chateau_Green":
        return green
    return gripper


parts = json.loads((root / "parts.json").read_text())
cad = np.load(root / "cad.npz")
ur = collection("02 • UR5")
tool = collection("03 • Robotiq 2F-85")
links = {}
parents = {"base_link": None, "robotiq_base_link": "wrist_3_link"}
joints = json.loads((root / "joints.json").read_text())
for key, j in joints.items():
    if not key.endswith("finger_knuckle_joint"):
        parents[j["link"]] = j["base"]
for name in parents:
    link = bpy.data.objects.new(name, None)
    link.empty_display_type = "PLAIN_AXES"
    link.empty_display_size = 0.01
    target = ur if name.endswith("_link") and not name.startswith("robotiq") else tool
    target.objects.link(link)
    links[name] = link
# USD joints define each arm link in its parent's local frame. At zero
# finger angle the gripper CAD links all use the same open-hand frame.
links["base_link"].matrix_basis = Matrix.LocRotScale(LEFT_MOUNT_POS, Quaternion(LEFT_MOUNT_ROT), None)
for name, obj in links.items():
    if parents[name]:
        obj.parent = links[parents[name]]
for key, degrees in zip(g.ARM_JOINT_NAMES, g.ARM_HOME_DEG, strict=True):
    j = joints[key]
    obj = links[j["link"]]
    obj.rotation_mode = "QUATERNION"
    obj.matrix_basis = Matrix(j["pre"]) @ Matrix.Rotation(math.radians(degrees), 4, "Z") @ Matrix(j["post"])
    obj["joint"] = key
    obj["home_deg"] = degrees
adapter = joints["AssemblerFixedJoint"]
links["robotiq_base_link"].matrix_basis = Matrix(adapter["pre"]) @ Matrix(adapter["post"])

for key, part in parts.items():
    name = part["parent"]
    body = links[name]
    label = name + (" • Pad" if part["is_pad"] else " • CAD")
    vertices, triangles = cad[key + "xyz"], cad[key + "tris"]
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata(vertices.tolist(), [], triangles.tolist())
    for mat in part["materials"]:
        mesh.materials.append(cad_material(mat))
    mesh.polygons.foreach_set("material_index", cad[key + "ids"])
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    mesh.update()
    mesh.normals_split_custom_set(cad[key + "normals"].tolist())
    visual = bpy.data.objects.new(label, mesh)
    body.users_collection[0].objects.link(visual)
    visual.parent = body


def light(name, xyz, aim, energy, color, width, height):
    bpy.ops.object.light_add(type="AREA", location=(-xyz[1] + 0.49, xyz[0], xyz[2]))
    obj = bpy.context.object
    put(obj, studio)
    aim = (-aim[1] + 0.49, aim[0], aim[2])
    obj.name = name
    obj.rotation_euler = (Vector(aim) - obj.location).to_track_quat("-Z", "Y").to_euler()
    obj.data.energy = energy
    obj.data.color = color
    obj.data.shape = "RECTANGLE"
    obj.data.size = width
    obj.data.size_y = height


light("Key softbox", (-0.71, -0.66, 1.41), (0, 0.01, 0.17), 47, (1, 0.96, 0.90), 1.2, 0.70)
light("Cool edge", (0.13, 1.16, 1.02), (0.02, 0.06, 0.24), 55, (0.68, 0.81, 1), 1, 0.32)
light("Side strip", (0.95, -0.55, 0.85), (0.12, 0.08, 0.22), 27, (0.85, 0.93, 1), 0.76, 0.25)
light("Overhead wash", (0.05, -0.08, 1.8), (0, 0.05, 0), 32, (1, 0.97, 0.94), 1.15, 0.85)
light("Front bounce", (-0.25, -0.83, 0.42), (0, 0.03, 0.2), 6, (0.78, 0.9, 1), 0.78, 0.55)


view_rot = (Vector(g.AIM) - Vector(g.EYE)).to_track_quat("-Z", "Y")
scene.camera = camera(
    "Overview", studio, Matrix.LocRotScale(g.EYE, view_rot, None), 24.0, 20.955, (0.02, 50.0)
)
scene.render.filepath = "//renders/UR5-Empty-"
scene.frame_set(1)
bpy.ops.object.select_all(action="DESELECT")
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "FILE_BROWSER" and area.spaces.active.params:
            # Clear the entire saved home directory before switching to a relative path.
            params = area.spaces.active.params
            params.directory = b" " * len(params.directory)
            params.directory = b"//"
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.clip_start = 0.005
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_zoom = 7
            space.shading.color_type = "MATERIAL"
            space.shading.light = "STUDIO"
            space.shading.show_cavity = True
            space.shading.cavity_type = "WORLD"
bpy.context.view_layer.objects.active = None
bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection.children[
    objects.name
]
scene["Layout"] = "Home, metric, Z up, tabletop z=0. Add task props in 05 • Objects."
bpy.ops.outliner.orphans_purge(do_recursive=True)
bpy.ops.wm.save_as_mainfile(filepath=str(root / "UR5-Empty.blend"), compress=True)


# The tabletop, four legs and camera mount share one visual layer.
# Isaac Lab builds the fixed colliders separately.
def export_scene(path, names, root_path):
    for obj in scene.objects:
        obj.select_set(obj.name in names)
    result = bpy.ops.wm.usd_export(
        filepath=str(path),
        selected_objects_only=True,
        root_prim_path=root_path,
        export_animation=False,
        convert_world_material=False,
        export_lights=False,
        export_custom_properties=False,
        author_blender_name=False,
        export_uvmaps=True,
        allow_unicode=False,
        triangulate_meshes=True,
    )
    if result != {"FINISHED"}:
        raise RuntimeError(f"USD export failed: {path}")


export_scene(root / "Workbench.usdc", {obj.name for obj in bench}, "/Bench")
usd = root / "UR5-Empty.usdc"
export_scene(
    usd,
    {
        obj.name
        for obj in scene.objects
        if studio not in obj.users_collection or obj == scene.camera or obj.name == "Workshop floor"
    },
    "/World",
)
stage = Usd.Stage.Open(str(usd))
stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
# Blender exports both cameras at the active render aspect. Set the RGB
# aperture of the table camera (USD camera units are tenths of a scene unit).
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.Camera) and "D435" in str(prim.GetPath()):
        lens = UsdGeom.Camera(prim)
        lens.GetVerticalApertureAttr().Set(
            lens.GetHorizontalApertureAttr().Get() * g.CAMERA_SIZE[1] / g.CAMERA_SIZE[0]
        )
UsdGeom.Xform.Define(stage, "/World/Objects")
dome = UsdLux.DomeLight.Define(stage, "/World/Light")
dome.CreateIntensityAttr(790)
dome.CreateColorAttr((0.75, 0.75, 0.75))
key = UsdLux.DistantLight.Define(stage, "/World/Key")
key.CreateIntensityAttr(1700)
key.CreateAngleAttr(12)
key.AddRotateXYZOp().Set((32.0, 22.0, 0.0))
stage.GetRootLayer().customLayerData = {
    "cameraSettings": {"Perspective": {"position": Gf.Vec3d(*g.EYE), "target": Gf.Vec3d(*g.AIM)}}
}
stage.GetRootLayer().Save()
print("Saved", usd, flush=True)
pack(usd, root / "UR5-Empty.usdz")
