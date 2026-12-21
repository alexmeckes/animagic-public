"""Render the actual exported skeletal GLB at source-video rate for comparison."""
from pathlib import Path
import json
import sys

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "animagic/blender")]
from _common import reset_scene, import_glb, setup_world, setup_render, add_lights

CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "delivery"
reference = np.load(CASE / "fit/reference120.npy")
reset_scene()
scene = bpy.context.scene
scene.render.fps = 60
objects = import_glb(CASE / "boar-walk-rigged.glb")
arm = next(obj for obj in objects if obj.type == "ARMATURE")
setup_world((.70, .75, .82))
setup_render(900, 12)
scene.render.resolution_y = 720
add_lights()
extent = float(max(reference.max((0, 1)) - reference.min((0, 1))))
center = Vector(((reference.min((0, 1)) + reference.max((0, 1))) / 2).tolist())
camera_data = bpy.data.cameras.new("Delivered GLB source view")
camera_data.type = "ORTHO"
camera_data.ortho_scale = extent * 1.55
camera = bpy.data.objects.new("Delivered GLB source view", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
direction = Vector((1, -.45, .48)).normalized()
camera.location = center + direction * extent * 4
camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
folder = OUT / "render24-source"
folder.mkdir(exist_ok=True)
projections = []
for index in range(121):
    sample_frame = index * 60 / 24
    scene.frame_set(int(sample_frame), subframe=sample_frame - int(sample_frame))
    scene.render.filepath = str(folder / f"{index:04d}.png")
    bpy.ops.render.render(write_still=True)
    lines = []
    for bone in arm.pose.bones:
        if bone.parent is None:
            continue
        pair = []
        for point in (bone.parent.head, bone.head):
            q = world_to_camera_view(scene, camera, arm.matrix_world @ point)
            pair.append([float(q.x) * 900, (1 - float(q.y)) * 720])
        lines.append(pair)
    projections.append(lines)
(OUT / "skeleton-projections24.json").write_text(json.dumps({"source": projections}) + "\n")
print("Rendered", len(projections), "actual exported GLB samples")
