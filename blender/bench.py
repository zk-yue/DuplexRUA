"""Bench visuals shared by the Blender scene and both USD exports (metres)."""

import bpy
import numpy as np
from mathutils import Vector

from isaac.workcell import geometry as g


def oak_surface(path):
    """Generate an original, low-contrast longitudinal oak albedo in linear RGB."""
    h, w = 1200, 2200
    samples_per_metre = 2000  # Texture domain only. Actual dimensions come from TABLE_SIZE.
    v, u = np.mgrid[0:h, 0:w].astype("f") / samples_per_metre
    rand = np.random.default_rng(435)

    def noise(rows, cols):
        samples = rand.standard_normal((rows, cols)).astype("f")
        a, b = v * ((rows - 1) / (h / samples_per_metre)), u * ((cols - 1) / (w / samples_per_metre))
        i, j = a.astype("i"), b.astype("i")
        a, b = a - i, b - j
        a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
        return (1 - a) * ((1 - b) * samples[i, j] + b * samples[i, j + 1]) + a * (
            (1 - b) * samples[i + 1, j] + b * samples[i + 1, j + 1]
        )

    # Each stave has a slightly different cut. Elliptical sections of concentric
    # growth rings form the cathedrals, with fine rays running along the board.
    mill = np.minimum((v * 15).astype("i"), 8)

    def vary(low, high):
        return rand.uniform(low, high, 9).astype("f")[mill]

    cut = (
        v
        - (mill + 0.5) / 15
        + vary(-0.07, 0.07)
        + 0.002 * noise(15, 5)
        + 0.002 * np.sin(9 * u + vary(0, 6))
        + 0.0004 * noise(30, 13)
    )
    r = np.sqrt(cut**2 + ((u - vary(-0.1, 1.1)) * vary(0.04, 0.11)) ** 2 + 0.00045)
    phase = r * vary(255, 415) + 0.27 * noise(30, 13) + 0.05 * noise(80, 42)
    rings = (0.5 + 0.5 * np.sin(2 * np.pi * phase)) ** 5
    pores = np.clip(noise(650, 95) - 1.15, 0, 2)
    tone = (
        vary(0.95, 1.05)
        + 0.048 * noise(62, 7)
        + 0.033 * noise(220, 13)
        + 0.038 * noise(580, 50)
        + 0.026 * noise(970, 530)
        - 0.095 * rings
        - 0.115 * pores
        + 0.02 * noise(20, 6)
    )
    rgba = np.ones((h, w, 4), dtype="f")
    for i, (base, spread) in enumerate(((0.57, 0.90), (0.315, 1.22), (0.135, 1.58))):
        rgba[:, :, i] = np.clip(base * (1 + spread * (tone - 1)), 0.03, 0.95)
    pixels = bpy.data.images.new("White oak", width=w, height=h, alpha=False, float_buffer=False)
    rgba[:, :, :3] = 1.055 * rgba[:, :, :3] ** (1 / 2.4) - 0.055
    pixels.pixels.foreach_set(rgba.ravel())
    pixels.filepath_raw = str(path)
    pixels.file_format = "PNG"
    pixels.save()
    bpy.data.images.remove(pixels)
    image = bpy.data.images.load(str(path))
    image.pack()
    # Blender serializes the full fixed-size string buffers, even after the
    # terminating NUL. Clear the original build paths before shortening them.
    image.filepath_raw = " " * len(image.filepath_raw.encode())
    image.filepath = "//oak.png"
    for packed in image.packed_files:
        packed.filepath = " " * len(packed.filepath.encode())
        packed.filepath = image.filepath
    return image


def make_bench(root, rig, table_cam, put, box, material):
    oak = material("Natural white oak", (0.55, 0.30, 0.13), 0, 0.48)
    tex = oak.node_tree.nodes.new("ShaderNodeTexImage")
    tex.location = (-400, 300)
    tex.image = oak_surface(root / "oak.png")
    oak.node_tree.links.new(tex.outputs["Color"], oak.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    black = material("Silk charcoal", (0.034, 0.045, 0.058), 0.55, 0.29)
    tube = material("Satin titanium", (0.24, 0.28, 0.33), 0.77, 0.29)
    bright = material("Machined aluminium", (0.54, 0.59, 0.65), 0.8, 0.26)
    blue = material("Anodized blue collar", (0.042, 0.25, 0.50), 0.52, 0.28)
    rubber = material("Soft grip", (0.012, 0.016, 0.022), 0.08, 0.54)
    board = put(box("Workcell table", g.TABLE_CENTER, g.TABLE_SIZE, oak, 0.003), rig)
    # Seam-free planar UV on the top. Wrap the edges into the same cut.
    mesh = board.data
    uv = mesh.uv_layers.active
    uv.name = "st"
    for f in mesh.polygons:
        for k in f.loop_indices:
            x, y, z = mesh.vertices[mesh.loops[k].vertex_index].co
            depth = g.TABLE_SIZE[2] / 2 - z
            uv.data[k].uv = (
                0.5 + (y - f.normal.y * depth) / g.TABLE_SIZE[1],
                0.5 + (x - f.normal.x * depth) / g.TABLE_SIZE[0],
            )
    white = material("White powder coat", g.LEG_WHITE, 0.08, 0.36)
    legs = [put(box(name, center, g.LEG_SIZE, white, 0.003), rig) for name, center in g.LEG_CENTERS.items()]

    # Under-table mounting shoe, completely clear of the wooden working surface.
    x, y = g.MAST_XY
    edge = g.FRONT_EDGE
    bottom = -g.TABLE_SIZE[2]
    z = bottom - 0.008
    parts = []

    def mount(obj):
        parts.append(put(obj, table_cam))
        return obj

    def pad(name, center, size, mat, bevel):
        return mount(box(name, center, size, mat, bevel))

    def rod(name, start, end, rad, mat, bevel=0.00055, sides=48):
        a, b = Vector(start), Vector(end)
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=sides, radius=rad, depth=(b - a).length, location=(a + b) * 0.5
        )
        obj = bpy.context.object
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = (b - a).to_track_quat("Z", "Y")
        obj.name = name
        for face in obj.data.polygons:
            face.use_smooth = len(face.vertices) == 4
        obj.data.materials.append(mat)
        mod = obj.modifiers.new("Edge radius", "BEVEL")
        mod.width, mod.segments = bevel, 3
        obj.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
        return mount(obj)

    def post(name, low, high, rad, mat, bevel=0.00055):
        return rod(name, (x, y, low), (x, y, high), rad, mat, bevel)

    # Centre the bolted plate under the front edge. Nothing clamps onto the top.
    start, end = edge - 0.082, x + 0.034
    pad("Mount_Shoe", ((start + end) / 2, y, z), (end - start, 0.078, 0.016), black, 0.005)
    for i, (dx, dy) in enumerate(((-0.065, -0.024), (-0.065, 0.024), (-0.017, -0.024), (-0.017, 0.024))):
        rod(
            "Mount_Bolt" + str(i),
            (edge + dx, y + dy, z - 0.012),
            (edge + dx, y + dy, z - 0.007),
            0.006,
            bright,
        )
    post("Mount_Plinth", z + 0.006, z + 0.019, 0.031, black, 0.002)
    post("Mount_BaseTrim", z + 0.019, z + 0.022, 0.027, blue)
    post("Mount_Socket", z + 0.022, 0.045, 0.026, black, 0.002)
    post("Mount_BaseSeal", 0.045, 0.05, 0.022, rubber)
    # Shorten both telescoping sections together. The upper end of the
    # column seats under the pivot, leaving the angled camera coupler clear.
    head = Vector(g.HEAD_CENTER)
    lock = 0.60 * head.z
    post("Mount_Mast", 0.047, lock, 0.018, tube)
    post("Mount_Lock", lock - 0.030, lock + 0.016, 0.022, black, 0.0016)
    post("Mount_LockTrim", lock - 0.023, lock - 0.020, 0.0224, blue)
    post("Mount_UpperSeal", lock + 0.016, lock + 0.020, 0.017, rubber)
    rod("Mount_LockPin", (x, y, lock), (x + 0.031, y, lock), 0.006, bright)
    rod("Mount_LockKnob", (x + 0.027, y, lock), (x + 0.042, y, lock), 0.011, black, 0.0015)
    post("Mount_UpperTube", lock + 0.015, head.z - 0.028, 0.013, black)
    post("Mount_Ferrule", head.z - 0.052, head.z - 0.015, 0.015, tube, 0.001)
    post("Mount_FerruleTrim", head.z - 0.046, head.z - 0.043, 0.0155, blue)
    # Tilt pivot along the optical X axis. The seat meets the back at local Z=-25 mm.
    right = Vector((0, 1, 0))
    rod("Mount_Pivot", head - right * 0.019, head + right * 0.019, 0.022, black, 0.002)
    for side in (-1, 1):
        rod(
            "Mount_Bearing" + str(side), head + side * right * 0.019, head + side * right * 0.021, 0.014, tube
        )
        rod("Mount_Axle" + str(side), head + side * right * 0.021, head + side * right * 0.023, 0.008, bright)
        rod(
            "Mount_Hex" + str(side),
            head + side * right * 0.023,
            head + side * right * 0.0235,
            0.004,
            black,
            0.0001,
            6,
        )
    outward = (head - Vector(g.CAMERA_POSITION)).normalized()
    # The back of the camera is 25 mm behind its optical origin.
    saddle_offset = g.COUPLER_LENGTH - 0.025 - 0.003
    rod("Mount_Neck", head - outward * saddle_offset, head - outward * 0.017, 0.010, black)
    seat = pad("Mount_Saddle", head - outward * saddle_offset, (0.006, 0.046, 0.018), black, 0.0018)
    seat.rotation_euler.y = -g.CAMERA_PITCH
    return [board, *legs, *parts]
