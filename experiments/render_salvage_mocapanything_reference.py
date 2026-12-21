"""Transparent neutral reference matching the saved fall's camera/material."""
import sys
import json
from pathlib import Path
import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'animagic/blender'), str(ROOT)]
from _common import (reset_scene, import_glb, mesh_objects, armature_objects,
                     apply_tracking_material, build_camera, setup_render, setup_world, add_lights)

out = ROOT/'experiments/out/salvage_mocapanything'
out.mkdir(parents=True, exist_ok=True)
reset_scene()
objects = import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
apply_tracking_material(mesh_objects(objects), armature_objects(objects)[0], style='noise')
setup_world(); setup_render(size=576, samples=16); add_lights()
scene = bpy.context.scene
scene.frame_set(0)
camera = json.loads((ROOT/'experiments/out/salvage_fall_multiview/cameras.json').read_text())['cameras']['v0']
scene.camera = build_camera(camera)
scene.render.resolution_x = scene.render.resolution_y = 576
scene.render.film_transparent = True
scene.render.image_settings.color_mode = 'RGBA'
scene.render.filepath = str(out/'reference.png')
bpy.ops.render.render(write_still=True)
