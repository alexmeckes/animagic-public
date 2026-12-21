"""Extract only Soldier rest anatomy and a matching transparent reference image."""
from pathlib import Path
import sys, json
import numpy as np
import bpy
from mathutils import Vector, Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'animagic/blender'))
from _common import reset_scene, import_glb, single_armature, bones_dfs, mesh_objects, setup_world, setup_render, add_lights, add_camera

OUT = ROOT / 'experiments/out/human_mocap_walk'
OUT.mkdir(parents=True, exist_ok=True)
assert not (OUT / 'reference.png').exists(), 'Preserve the frozen reference.'
reset_scene()
objects = import_glb(ROOT / 'experiments/out/salvage_run_control/reference/Soldier.glb')
for obj in bpy.data.objects:
    obj.animation_data_clear()
arm = single_armature()
for bone in arm.pose.bones:
    bone.matrix_basis = Matrix.Identity(4)
arm.data.pose_position = 'REST'
bpy.context.view_layer.update()
bones = bones_dfs(arm)
heads = np.array([arm.matrix_world @ b.head_local for b in bones])
tails = np.array([arm.matrix_world @ b.tail_local for b in bones])
parents = np.array([bones.index(b.parent) if b.parent else -1 for b in bones])
names = np.array([b.name for b in bones])
assert parents[0] == -1 and all(0 <= parents[j] < j for j in range(1, len(bones)))
assert np.min(np.linalg.norm(heads[1:] - heads[parents[1:]], axis=1)) > 1e-6
deps = bpy.context.evaluated_depsgraph_get()
vertices = []
for obj in mesh_objects(objects):
    ev = obj.evaluated_get(deps)
    mesh = ev.to_mesh()
    vertices.extend([ev.matrix_world @ v.co for v in mesh.vertices])
    ev.to_mesh_clear()
vertices = np.array(vertices)
setup_world(); setup_render(768, 16); add_lights()
center = Vector(((vertices.min(0) + vertices.max(0)) / 2).tolist())
camera = add_camera(center, Vector((1, 2, .25)), float(np.linalg.norm(np.ptp(vertices, axis=0))), points=vertices, margin=1.18)
bpy.context.view_layer.update()
scene = bpy.context.scene
scene.render.film_transparent = True
scene.render.image_settings.color_mode = 'RGBA'
scene.render.filepath = str(OUT / 'reference.png')
bpy.ops.render.render(write_still=True)
np.savez_compressed(OUT / 'reference-rig.npz', heads=heads, tails=tails, parents=parents, names=names, camera_world=np.array(camera.matrix_world), mesh_height=np.ptp(vertices[:, 2]))
(OUT / 'reference-audit.json').write_text(json.dumps(dict(
    source='Saved Three.js/Mixamo Soldier.glb; rest only', joints=len(bones),
    animations_consumed=False, all_object_animation_data_cleared=True,
    pose_position=arm.data.pose_position, coordinate='Blender world meters, Z up; Soldier faces +Y',
    scope='Independent human reference, no target anatomy or SAM poses. Existing skin/materials unchanged. No deformation readiness claimed.',
    camera_world=np.array(camera.matrix_world).tolist(), mesh_height=float(np.ptp(vertices[:, 2]))), indent=2) + '\n')
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / 'reference.blend'))
