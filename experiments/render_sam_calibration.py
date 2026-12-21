"""Render frozen Salvage poses with an independently checked camera contract.

Run with Blender. This is a static recovery benchmark, not a generated action.
"""
from pathlib import Path
import hashlib
import json
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'animagic/blender'))
from _common import reset_scene, import_glb, armature_objects, mesh_objects, setup_world, setup_render, add_lights

OUT = ROOT / 'experiments/out/sam_calibration'
CHAR = ROOT / 'runs/salvage-conditioned-tumble/rig'
KNOWN = ROOT / 'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz'
POSES = [('standing', 1), ('reaching', 4), ('prone', 5)]


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT / 'truth.npz').exists(), 'Preserve completed calibration inputs'
    reset_scene()
    objects = import_glb(CHAR / 'rigged.glb')
    arm = armature_objects(objects)[0]
    meshes = mesh_objects(objects)
    arm.animation_data_clear()
    assert np.allclose(np.array(arm.matrix_world), np.eye(4), atol=1e-6)
    rig = np.load(CHAR / 'rig_data.npz')
    names = json.loads(str(rig['bone_names']))
    known = np.load(KNOWN)
    setup_world(); setup_render(size=960, samples=32); add_lights()
    scene = bpy.context.scene
    scene.render.resolution_x = 960; scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = 'RGBA'
    positions = []; rotations = []; vertices = []; audits = []

    def set_pose(p, r):
        for j, name in enumerate(names):
            matrix = np.eye(4)
            matrix[:3, :3] = r[j] @ np.array(arm.data.bones[name].matrix_local)[:3, :3]
            matrix[:3, 3] = p[j]
            arm.pose.bones[name].matrix = Matrix(matrix.tolist())
            bpy.context.view_layer.update()
        actual = np.array([list(arm.pose.bones[n].head) for n in names])
        assert np.max(abs(actual - p)) < 1e-5
        return float(np.max(abs(actual - p)))

    def evaluated_vertices():
        result = []
        for obj in meshes:
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mesh = evaluated.to_mesh()
            result.extend([list(evaluated.matrix_world @ v.co) for v in mesh.vertices])
            evaluated.to_mesh_clear()
        return np.asarray(result)

    for label, idx in POSES:
        p = known['position'][idx].copy(); r = known['R'][idx].copy()
        if label == 'reaching':
            # The historical pose named forward_reach actually spreads its arms.
            # Author an upright forward reach from rest, without inferred joints.
            p = rig['heads'].copy(); r = np.tile(np.eye(3), (len(names),1,1))
            for upper, lower, hand, side in [(13,14,15,1),(19,20,21,-1)]:
                for bone, child, direction in [(upper,lower,[side*.08,-1,-.10]),(lower,hand,[0,-1,.15])]:
                    rest_direction = Vector(rig['heads'][child]-rig['heads'][bone]).normalized()
                    r[bone] = np.array(rest_direction.rotation_difference(Vector(direction).normalized()).to_matrix())
                r[hand] = r[lower]
            for j, parent in enumerate(rig['parents']):
                if parent >= 0:
                    p[j] = p[parent] + r[parent] @ (rig['heads'][j]-rig['heads'][parent])
        set_pose(p, r)
        p[:, 2] -= evaluated_vertices()[:, 2].min()
        error = set_pose(p, r)
        positions.append(p); rotations.append(r); vertices.append(evaluated_vertices())
        audits.append(dict(pose=label, posed_joint_max_error=error))

    points = np.concatenate(vertices)
    center = (points.min(0) + points.max(0)) / 2
    source = json.loads((CHAR / 'turnaround/cameras.json').read_text())['cameras']['side_high']
    rotation = np.array(source['matrix_world'])[:3, :3]
    # Keep the source's 30-degree pitch, while fitting all three complete poses.
    f = 960 * 50 / 36
    local = (points - center) @ rotation
    distance = float(np.max(local[:, 2] + np.maximum(abs(local[:, 0])*f/(480*.82), abs(local[:, 1])*f/(270*.82))))
    bpy.ops.object.camera_add()
    camera = bpy.context.object; camera.name = 'CalibrationCamera'
    camera.data.lens = 50; camera.data.sensor_width = 36; camera.data.sensor_fit = 'HORIZONTAL'
    camera.data.shift_x = 0; camera.data.shift_y = 0
    world = np.eye(4); world[:3, :3] = rotation; world[:3, 3] = center + rotation[:, 2]*distance
    camera.matrix_world = Matrix(world.tolist()); scene.camera = camera
    bpy.context.view_layer.update()
    # Use the evaluated Blender transform; verify OpenCV conversion against Blender projection.
    world = np.array(camera.matrix_world)
    cv = ((points - world[:3, 3]) @ world[:3, :3]) * [1, -1, -1]
    roundtrip = (cv * [1, -1, -1]) @ world[:3, :3].T + world[:3, 3]
    pixel = cv[:, :2] / cv[:, 2:] * f + [480, 270]
    indices = np.arange(0, len(points), max(1, len(points)//300))
    independent = np.array([[v.x*960, (1-v.y)*540] for v in [world_to_camera_view(scene, camera, Vector(points[i])) for i in indices]])
    projection_error = float(abs(pixel[indices] - independent).max())
    assert projection_error < .002 and np.max(abs(roundtrip-points)) < 1e-5
    assert (cv[:, 2] > 0).all() and (pixel > [0, 0]).all() and (pixel < [960, 540]).all()
    save(OUT/'camera.json', dict(matrix_world=world.tolist(), K=[[f,0,480],[0,f,270],[0,0,1]], resolution=[960,540], pitch_degrees=30, projection_max_error_pixels=projection_error, roundtrip_max_error=float(abs(roundtrip-points).max()), contract='OpenCV X right/Y down/Z forward -> Blender world Z up; exact rendered camera, not an AI-video camera prior.'))
    for i, (label, _) in enumerate(POSES):
        set_pose(positions[i], rotations[i])
        camera.matrix_world = Matrix(world.tolist())
        scene.render.filepath = str(OUT / (label+'.png')); bpy.ops.render.render(write_still=True)
        # Second view is diagnostic truth only; it is never sent as extra observation.
        other = world.copy()
        q = np.array([[0,-1,0],[1,0,0],[0,0,1]])
        other[:3,:3] = q @ world[:3,:3]
        other[:3,3] = center + q @ (world[:3,3]-center)
        camera.matrix_world = Matrix(other.tolist())
        scene.render.filepath = str(OUT / (label+'-orthogonal.png')); bpy.ops.render.render(write_still=True)
    np.savez_compressed(OUT/'truth.npz', positions=positions, rotations=rotations, labels=[p[0] for p in POSES], vertices=vertices, bone_names=names)
    save(OUT/'render-audit.json',dict(poses=audits, scope='Frozen original mesh, materials and binding. Translated each pose to minimum surface Z=0 for framing only. No target skin qualification; all poses are static.', hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [KNOWN,CHAR/'rigged.glb',CHAR/'rig_data.npz',Path(__file__)]}))
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'calibration.blend'))


if __name__ == '__main__':
    main()
