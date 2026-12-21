"""Same frozen H3 control, changing only the source camera elevation to level."""
from pathlib import Path
import json
import sys
import numpy as np
import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'animagic/blender'), str(ROOT)]
from _common import reset_scene, import_glb, armature_objects, setup_world, setup_render, add_lights, build_camera

OUT = ROOT/'experiments/out/h3_camera_explore/level-reference'
OUT.mkdir(parents=True, exist_ok=False)
(OUT/'truth').mkdir()
reset_scene()
objects = import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
arm = armature_objects(objects)[0]
arm.animation_data_clear()
rig = np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz')
names = json.loads(str(rig['bone_names']))
pose = np.load(ROOT/'experiments/out/h3_camera_control/known_pose.npz')
P, R = pose['position'], pose['R']
for j, name in enumerate(names):
    rest = np.array(arm.data.bones[name].matrix_local)
    mat = np.eye(4)
    mat[:3, :3] = R[j] @ rest[:3, :3]
    mat[:3, 3] = P[j]
    arm.pose.bones[name].matrix = Matrix(mat.tolist())
    bpy.context.view_layer.update()
error = float(abs(np.array([list(arm.pose.bones[n].head) for n in names])-P).max())
assert error < 1e-5
setup_world((1, 1, 1))
setup_render(size=1280, samples=16)
add_lights()
scene = bpy.context.scene
scene.render.film_transparent = True
scene.render.image_settings.color_mode = 'RGBA'
source = json.loads((ROOT/'experiments/out/h3_camera_control/render_audit.json').read_text())['source_camera']
cam = build_camera(source)
old = np.array(cam.matrix_world)
# Preserve the original look-at point on the world vertical axis and radial distance.
distance = float(np.linalg.norm(old[:2, 3])/np.linalg.norm(old[:2, 2]))
target = old[:3, 3] - distance*old[:3, 2]
cam.location = Vector((target[0]+distance, target[1], target[2]))
cam.rotation_mode = 'QUATERNION'
cam.rotation_quaternion = (Vector(target)-cam.location).to_track_quat('-Z', 'Y')
bpy.context.view_layer.update()
initial = np.array(cam.matrix_world)
views = []
for angle in range(-180, 180, 15):
    theta = np.deg2rad(angle)
    turn = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    mat = initial.copy()
    mat[:3, :3] = turn @ initial[:3, :3]
    mat[:3, 3] = target + turn @ (initial[:3, 3]-target)
    cam.matrix_world = Matrix(mat.tolist())
    scene.render.filepath = str(OUT/f'truth/{angle:+04d}.png')
    bpy.ops.render.render(write_still=True)
    views.append(dict(angle=angle, matrix_world=mat.tolist()))
(OUT/'render_audit.json').write_text(json.dumps(dict(joint_max_error=error, target=target.tolist(), distance=distance,
    source_camera=source, views=views, change='Only camera: zero elevation, same look-at point, distance, lens, shifts. Pose, mesh and lighting unchanged.'), indent=2)+'\n')
