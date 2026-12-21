"""Static character references only; never pretend these are known fall poses."""
import json
from pathlib import Path
import sys

import bpy

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'animagic/blender'));sys.path.insert(0,str(ROOT))
from _common import reset_scene,import_glb,mesh_objects,armature_objects,apply_tracking_material,build_camera,setup_render,setup_world,add_lights

out=ROOT/'experiments/out/salvage_fall_multiview'
reset_scene();objs=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
meshes=mesh_objects(objs);arm=armature_objects(objs)[0]
colors=apply_tracking_material(meshes,arm,style='noise')
setup_world();setup_render(size=576,samples=16);add_lights()
scene=bpy.context.scene;scene.frame_set(0)
cameras=json.loads((out/'cameras.json').read_text())['cameras']
for name,params in cameras.items():
    camera=build_camera(params);scene.camera=camera
    scene.render.resolution_x=576;scene.render.resolution_y=576
    scene.render.filepath=str(out/'rest_views'/(name+'.png'));bpy.ops.render.render(write_still=True)
(out/'rest_views/colors.json').write_text(json.dumps(colors,indent=2)+'\n')
