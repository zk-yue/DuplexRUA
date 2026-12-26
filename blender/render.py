"""Render on OptiX or the CPU, without modifying user preferences."""

import os

import bpy

scene = bpy.context.scene
scene.cycles.samples = int(os.getenv("WORKCELL_SAMPLES", scene.cycles.samples))
scene.render.resolution_percentage = int(os.getenv("WORKCELL_PERCENT", 100))
scene.render.use_persistent_data = True

if os.getenv("WORKCELL_DEVICE", "OPTIX").upper() == "CPU":
    scene.cycles.device = "CPU"
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
else:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    if not any(d.use for d in prefs.devices):
        raise RuntimeError("OptiX unavailable. Set WORKCELL_DEVICE=CPU to render on the CPU.")
    scene.cycles.device = "GPU"
    scene.cycles.denoiser = "OPTIX"
    print("Render devices", [d.name for d in prefs.devices if d.use])

if os.getenv("WORKCELL_D435") == "1":
    scene.camera = scene.objects["D435 RGB"]
    scene.render.resolution_x, scene.render.resolution_y = scene.camera["image_size"]
elif os.getenv("WORKCELL_TOP") == "1":
    # A separate alignment check, without changing the saved cameras or the D435.
    import math

    table = scene.objects["Workcell table"]
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 1.38
    scene.camera.location = (table.location.x, table.location.y, 2.5)
    scene.camera.rotation_euler = (0, 0, math.pi / 2)
    scene.render.resolution_x, scene.render.resolution_y = 1440, 1280
elif os.getenv("WORKCELL_FULL") == "1" or os.getenv("WORKCELL_CLEARANCE") == "1":
    # Frame the entire stand and floor contact without saving any camera edits.
    import sys
    from pathlib import Path

    from mathutils import Vector

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isaac.workcell.geometry import FULL_AIM, FULL_EYE

    eye, aim, lens = FULL_EYE, FULL_AIM, 53.333333
    if os.getenv("WORKCELL_CLEARANCE") == "1":
        eye, aim, lens = (3.23, -3.20, 1.14), (0.405, 0, -0.16), 54.0
    scene.camera.location = eye
    scene.camera.rotation_euler = (Vector(aim) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    scene.camera.data.lens = lens
    scene.render.resolution_x, scene.render.resolution_y = 1440, 1800
    # Light the white legs beneath the tabletop in this inspection render.
    bpy.ops.object.light_add(type="AREA", location=(1.18, -1.22, -0.40))
    fill = bpy.context.object
    fill.rotation_euler = (Vector((0.45, 0, -0.55)) - fill.location).to_track_quat("-Z", "Y").to_euler()
    fill.data.shape = "RECTANGLE"
    fill.data.size, fill.data.size_y = 0.85, 0.90
    fill.data.energy = 32
