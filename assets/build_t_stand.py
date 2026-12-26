"""Build the common static T-stand visual with Blender's bundled USD bindings.

Run from the project root with:
blender -b --factory-startup --python-exit-code 1 --python assets/build_t_stand.py
"""

import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bmesh
import bpy
from mathutils import Quaternion, Vector

os.environ.setdefault("USD_WRITE_NEW_USDC_FILES_AS_VERSION", "0.8.0")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaac.workcell import t_stand as stand  # noqa: E402 - Blender needs the project path first

WHITE = ((0.865, 0.852, 0.805), 0.08, 0.36)
STEEL = ((0.38, 0.39, 0.41), 0.70, 0.31)
IVORY = ((0.70, 0.672, 0.60), 0.0, 0.54)
Z = stand.CROSSBAR_Z
R = stand.TUBE_RADIUS
PARTS = []


def block(position, size, rotation=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=position)
    obj = bpy.context.object
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Quaternion() if rotation is None else rotation
    return obj


def disk(position, radius, depth, rotation=None, sides=48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=sides, radius=radius, depth=depth, location=position)
    obj = bpy.context.object
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Quaternion() if rotation is None else rotation
    return obj


def subtract(obj, cutter):
    boolean = obj.modifiers.new("Through hole", "BOOLEAN")
    boolean.operation = "DIFFERENCE"
    boolean.object = cutter
    boolean.solver = "EXACT"
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=boolean.name)
    bpy.data.objects.remove(cutter, do_unlink=True)


def finish(obj, name, color=WHITE, bevel=0.0005):
    obj.name = name
    obj.data.set_sharp_from_angle(angle=math.radians(27))
    for face in obj.data.polygons:
        face.use_smooth = True
    if bevel:
        rim = obj.modifiers.new("Edge break", "BEVEL")
        rim.width = bevel
        rim.segments = 4
        rim.limit_method = "ANGLE"
        rim.harden_normals = True
        rim.angle_limit = math.radians(28)
    PARTS.append((obj, color))


def welded_tube():
    # The two equal-radius tubes intersect on z = Z - abs(y). Construct
    # their shared saddle directly so the upright meets the whole beam.
    mesh = bmesh.new()
    vertices = {}

    def vertex(x, y, z):
        key = tuple(round(value, 9) for value in (x, y, z))
        if key not in vertices:
            vertices[key] = mesh.verts.new(key)
        return vertices[key]

    for sign in (-1, 1):
        end, saddle, neck, foot = [], [], {}, {}
        for i in range(96):
            angle = math.tau * i / 96
            x, dz = R * math.cos(angle), R * math.sin(angle)
            y = sign * max(0, -dz)
            # Both miter cuts lie flush against the backs of the plates.
            end.append(vertex(x, sign * (stand.CROSSBAR_HALF_SPAN + dz), Z + dz))
            saddle.append(vertex(x, y, Z + dz))
            if i >= 48 or i == 0:
                # End the weld's shading transition just below the joint.
                neck[i] = vertex(x, y, Z - R - 0.006)
                foot[i] = vertex(x, y, stand.GROUND_Z)
        mesh.faces.new(end)
        for i in range(96):
            j = (i + 1) % 96
            mesh.faces.new((end[i], end[j], saddle[j], saddle[i]))
            if i >= 48:
                mesh.faces.new((saddle[i], saddle[j], neck[j], neck[i]))
                mesh.faces.new((neck[i], neck[j], foot[j], foot[i]))
    mesh.faces.new(
        [
            vertex(R * math.cos(math.tau * i / 96), R * math.sin(math.tau * i / 96), stand.GROUND_Z)
            for i in range(96)
        ]
    )
    assert all(edge.is_manifold for edge in mesh.edges)
    bmesh.ops.recalc_face_normals(mesh, faces=list(mesh.faces))
    if mesh.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(mesh, faces=list(mesh.faces))
    body = bpy.data.meshes.new("Saddle")
    mesh.to_mesh(body)
    mesh.free()
    tube = bpy.data.objects.new("Tube", body)
    bpy.context.scene.collection.objects.link(tube)
    finish(tube, "WeldedTube", bevel=0.0014)


def flange(label, position, rotation, occupied):
    center = Vector(position)
    q = Quaternion(rotation)
    thickness = stand.FLANGE_THICKNESS
    plate = disk(center, stand.FLANGE_RADIUS, thickness, q, sides=96)
    for i in range(4):
        theta = (i + 0.5) * math.pi / 2
        hole = center + q @ Vector((0.063 * math.cos(theta), 0.063 * math.sin(theta), 0))
        subtract(plate, disk(hole, 0.0045, 0.022, q, sides=32))
        if occupied:
            bolt = hole - q @ Vector((0, 0, thickness / 2 + 0.002))
            finish(disk(bolt, 0.0065, 0.004, q, 6), f"BaseBolt{i}", STEEL, 0.0003)
    finish(plate, label, bevel=0.0007)


def top_bracket():
    finish(block((0, 0, Z + 0.044), (0.038, 0.053, 0.034)), "BracketNeck", bevel=0.002)
    finish(block((0, 0, Z + 0.062), (0.040, 0.058, 0.002)), "BracketFoot")
    hinge = Vector((0, 0, Z + 0.085))
    tilt = Quaternion((0, 1, 0), math.radians(38))
    pivot = Quaternion((1, 0, 0), math.pi / 2)
    plate_center = hinge + tilt @ Vector((0, 0, 0.011))
    tab = block(plate_center, (0.054, 0.053, 0.0025), tilt)
    subtract(tab, disk(plate_center, 0.0032, 0.01, tilt))
    finish(tab, "TopPlate")
    for side, sign in (("Left", 1), ("Right", -1)):
        upright = block((0, sign * 0.028, Z + 0.0775), (0.032, 0.002, 0.031))
        finish(upright, side + "Ear", bevel=0.0007)
        wall = hinge + tilt @ Vector((0, sign * 0.0255, 0.002))
        finish(block(wall, (0.054, 0.002, 0.017), tilt), side + "Cheek")
        finish(disk((0, sign * 0.030, hinge.z), 0.0054, 0.003, pivot, 6), side + "Nut", STEEL)
    finish(disk(hinge, 0.0028, 0.064, pivot), "BracketPivot", STEEL)


def supply_lead():
    # The short white power lead is fixed to the stand, independent of the task cable.
    # The base CAD includes the first 110 mm (from the axis) of the outlet.
    base = Quaternion(stand.LEFT_MOUNT_ROT)
    outlet = Vector(stand.LEFT_MOUNT_POS) + base @ Vector((0, 0.110, 0.0085))
    tangent = base @ Vector((0, 1, 0))
    sleeve = disk(outlet - 0.017 * tangent, 0.0054, 0.038, tangent.to_track_quat("Z", "Y"))
    finish(sleeve, "StrainRelief", IVORY, 0.001)
    points = [
        outlet,
        outlet + 0.009 * tangent,
        (0, 0.113, Z - 0.160),
        (0, 0.096, Z - 0.200),
        (0, 0.078, Z - 0.235),
        (0.015, 0.043, Z - 0.296),
        (0.035, 0.026, Z - 0.333),
        (0.035, 0.026, Z - 0.385),
        (0.035, 0.026, stand.GROUND_Z),
    ]
    path = bpy.data.curves.new("Lead", "CURVE")
    path.dimensions = "3D"
    path.resolution_u = 12
    path.bevel_depth = 0.003
    path.bevel_resolution = 3
    path.use_fill_caps = True
    spline = path.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for p, co in zip(spline.bezier_points, points, strict=True):
        p.co = co
        p.handle_left_type = p.handle_right_type = "AUTO"
    obj = bpy.data.objects.new("SupplyLead", path)
    bpy.context.scene.collection.objects.link(obj)
    PARTS.append((obj, IVORY))
    for i in (3, 4):
        center = Vector(points[i])
        q = (Vector(points[i - 1]) - Vector(points[i + 1])).to_track_quat("Z", "Y")
        finish(block(center, (0.021, 0.024, 0.034), q), f"LeadClip{i}", WHITE, 0.003)
        finish(block(center, (0.0214, 0.0244, 0.001), q), f"LeadSeam{i}", IVORY, 0.0003)
    finish(disk((0, 0, Z - 0.335), R + 0.0014, 0.004), "CableTie", IVORY)
    finish(block((0.035, 0.026, Z - 0.335), (0.012, 0.011, 0.005)), "TieHead", IVORY)


def write_usd(path):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/TStand")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    materials = {}
    for name, params in [("Enamel", WHITE), ("Stainless", STEEL), ("Lead", IVORY)]:
        rgb, metal, rough = params
        material = UsdShade.Material.Define(stage, "/TStand/Looks/" + name)
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[params] = material
    graph = bpy.context.evaluated_depsgraph_get()
    for obj, params in PARTS:
        result = obj.evaluated_get(graph)
        mesh = result.to_mesh()
        transform = result.matrix_world
        rotation = transform.to_3x3()
        model = UsdGeom.Mesh.Define(stage, "/TStand/" + obj.name)
        points = [Gf.Vec3f(*(transform @ vertex.co)) for vertex in mesh.vertices]
        model.CreatePointsAttr(points)
        model.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
        # Preserve the Boolean cutouts. A triangle fan across a concave USD
        # polygon would fill the flange holes in the Isaac RTX viewport.
        mesh.calc_loop_triangles()
        corners = [index for tri in mesh.loop_triangles for index in tri.loops]
        normals = [Gf.Vec3f(*(rotation @ normal.vector)) for normal in mesh.corner_normals]
        model.CreateFaceVertexCountsAttr([3] * len(mesh.loop_triangles))
        model.CreateFaceVertexIndicesAttr([mesh.loops[i].vertex_index for i in corners])
        model.CreateNormalsAttr([normals[i] for i in corners])
        model.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        model.CreateSubdivisionSchemeAttr("none")
        model.CreateDisplayColorAttr([params[0]])
        UsdShade.MaterialBindingAPI.Apply(model.GetPrim()).Bind(materials[params])
        result.to_mesh_clear()
    with TemporaryDirectory(dir=path.parent) as tmp:
        output = Path(tmp) / path.name
        if not stage.GetRootLayer().Export(str(output)):
            raise RuntimeError("Failed to export stand USD")
        check = Usd.Stage.Open(str(output))
        assert check.GetDefaultPrim().GetName() == "TStand"
        assert sum(p.IsA(UsdGeom.Mesh) for p in check.Traverse()) == len(PARTS)
        output.replace(path)
    print(f"Wrote {len(PARTS)} stand meshes to {path}")


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    welded_tube()
    flange("UR5Flange", stand.LEFT_FLANGE_POS, stand.LEFT_MOUNT_ROT, True)
    flange("FreeFlange", stand.RIGHT_FLANGE_POS, stand.RIGHT_MOUNT_ROT, False)
    top_bracket()
    supply_lead()
    write_usd(stand.STAND_USD)
