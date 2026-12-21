"""Render the actual new boar skin and project its real joint hierarchy."""
from pathlib import Path
import sys, json, hashlib
import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'animagic/blender')]
from _common import reset_scene, import_glb, mesh_objects, setup_world, setup_render, add_lights

case = ROOT / 'experiments/out/boar_walk'
out = case / 'skintokens'
reset_scene()
objects = import_glb(out / 'raw_transfer.glb')
armatures = [o for o in objects if o.type == 'ARMATURE']
assert len(armatures) == 1
armature = armatures[0]
meshes = mesh_objects(objects)
assert len(meshes) == 1 and meshes[0].data.shape_keys is None
assert any(m.type == 'ARMATURE' and m.object == armature for m in meshes[0].modifiers)
armature.data.pose_position = 'REST'
setup_world((.68, .73, .79))
setup_render(960, 20)
scene = bpy.context.scene
scene.render.resolution_y = 760
add_lights()
vertices = np.load(case / 'original-mesh.npz')['vertices']
center = Vector(((vertices.min(0) + vertices.max(0)) / 2).tolist())
camera_data = bpy.data.cameras.new('Boar rig review')
camera_data.type = 'ORTHO'
camera_data.ortho_scale = 1.45
camera = bpy.data.objects.new('Boar rig review', camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
record = {'representation': 'Static original mesh with SkinTokens skin and actual joint hierarchy; not animated',
          'rig_sha256': hashlib.sha256((out / 'raw_transfer.glb').read_bytes()).hexdigest(),
          'bone_count': len(armature.data.bones), 'views': {}}
for name, direction in [('source', (1, -.45, .48)), ('opposite', (-1, .45, .48)),
                        ('front', (0, -1, .25)), ('top', (0, 0, 1))]:
    direction = Vector(direction).normalized()
    camera.location = center + direction * 4
    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    scene.render.filepath = str(out / f'rig-{name}.png')
    bpy.ops.render.render(write_still=True)
    points, links = {}, []
    for bone in armature.pose.bones:
        q = world_to_camera_view(scene, camera, armature.matrix_world @ bone.head)
        points[bone.name] = [float(q.x) * 960, (1 - float(q.y)) * 760]
        if bone.parent:
            links.append([bone.parent.name, bone.name])
    record['views'][name] = {'points': points, 'links': links}
(out / 'rig-projections.json').write_text(json.dumps(record, indent=2) + '\n')
