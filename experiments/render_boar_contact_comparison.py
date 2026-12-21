"""Render equal-scale baseline/follow-up skeletal exports with a z=0 guide."""
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "animagic/blender")]
from _common import reset_scene, import_glb, setup_world, setup_render, add_lights

CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "contact-fit-followup/review"
OUT.mkdir(parents=True, exist_ok=True)


def render(stem, label, direction, frames):
    reset_scene()
    scene = bpy.context.scene
    scene.render.fps = 60
    import_glb(CASE / f"{stem}.glb")
    setup_world((.75, .79, .84))
    setup_render(600, 8)
    scene.render.resolution_y = 460
    add_lights()
    # The plane and rail are diagnostics for z=0 in the static original mesh;
    # source-video ground is unknown and this line is not an observed ground ray.
    bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, -.002))
    plane = bpy.context.object
    plane.name = "inferred z=0 floor"
    floor_mat = bpy.data.materials.new("diagnostic gray floor")
    floor_mat.diffuse_color = (.66, .70, .72, 1)
    plane.data.materials.append(floor_mat)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(.085 if direction[0] > 0 else -.085, 0, .002))
    rail = bpy.context.object
    rail.name = "inferred floor reference rail"
    rail.scale = (.002, 1.3, .003)
    rail_mat = bpy.data.materials.new("inferred floor orange")
    rail_mat.diffuse_color = (1.0, .36, .04, 1)
    rail_mat.use_nodes = True
    principled = rail_mat.node_tree.nodes.get("Principled BSDF")
    principled.inputs["Base Color"].default_value = (1.0, .36, .04, 1)
    principled.inputs["Emission Color"].default_value = (.7, .17, 0, 1)
    principled.inputs["Emission Strength"].default_value = .4
    rail.data.materials.append(rail_mat)
    camera_data = bpy.data.cameras.new("contact review")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 1.5
    camera = bpy.data.objects.new("contact review", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    center = Vector((0, 0, .29))
    look = Vector(direction).normalized()
    camera.location = center + look * 4
    camera.rotation_euler = (-look).to_track_quat("-Z", "Y").to_euler()
    folder = OUT / label
    folder.mkdir(exist_ok=True)
    for frame in frames:
        scene.frame_set(frame * 10)
        scene.render.filepath = str(folder / f"{frame:02d}.png")
        bpy.ops.render.render(write_still=True)


render("boar-walk-rigged", "baseline-source", (1, -.45, .48), range(31))
render("boar-walk-contact-followup", "followup-source", (1, -.45, .48), range(31))
render("boar-walk-rigged", "baseline-opposite", (-1, .45, .48), [0, 6, 12, 18, 24, 30])
render("boar-walk-contact-followup", "followup-opposite", (-1, .45, .48), [0, 6, 12, 18, 24, 30])
