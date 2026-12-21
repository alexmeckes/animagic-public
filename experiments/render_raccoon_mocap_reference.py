"""Transparent rest reference matching the saved raccoon's tracking appearance."""
from pathlib import Path
import sys,json
import bpy
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'animagic/blender'),str(ROOT)]
from _common import reset_scene,import_glb,mesh_objects,single_armature,apply_tracking_material,setup_world,setup_render,add_lights,build_camera
OUT=ROOT/'experiments/out/raccoon_mocap_walk';assert not (OUT/'reference.png').exists()
reset_scene();objs=import_glb(ROOT/'runs/raccoon-fresh/rig/rigged.glb');arm=single_armature();arm.animation_data_clear();arm.data.pose_position='REST'
apply_tracking_material(mesh_objects(objs),arm,style='noise')
setup_world();setup_render(768,16);add_lights()
cams=json.loads((ROOT/'runs/raccoon-fresh/rig/turnaround/cameras.json').read_text())
camera=build_camera(cams['cameras']['three_quarter'])
s=bpy.context.scene;s.camera=camera
# Preserve the saved camera aspect and intrinsics; only alpha changes.
s.render.resolution_x=1280;s.render.resolution_y=720;s.render.film_transparent=True;s.render.image_settings.color_mode='RGBA'
s.render.filepath=str(OUT/'reference.png');bpy.ops.render.render(write_still=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'reference.blend'))
