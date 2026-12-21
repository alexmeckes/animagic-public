"""Render candidate under the frozen baseline's cameras, without shape repairs."""
from pathlib import Path
import json
import shutil
import sys
import numpy as np
import bpy
from mathutils import Vector

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R), str(R/'animagic/blender')]
from _common import reset_scene, setup_world, setup_render, add_lights

P = R/'experiments/out/dog_turn_hop_soft_latent'
B = R/'experiments/out/dog_turn_hop_stage1_overlap'
audit = json.loads((B/'render-audit.json').read_text())
raw = np.load(P/'candidate/deformations_vertices.npy')
faces = np.load(P/'candidate/deformations_faces.npy')
baseline_raw = np.load(P/'baseline/deformations_vertices.npy')
assert np.array_equal(faces, np.load(P/'baseline/deformations_faces.npy'))
independent = []
for i in range(31):
    a = np.load(P/f'independent/{i:04d}.npz')
    used, inv = np.unique(a['faces'], return_inverse=True)
    independent.append((a['vertices'][used], inv.reshape(a['faces'].shape)))
lo, hi = np.asarray(audit['bounds'])
center = Vector(((lo+hi)/2).tolist())
extent = float(np.max(hi-lo))
reset_scene()
setup_world((.63,.68,.75))
setup_render(720,16)
add_lights()
s = bpy.context.scene
s.render.resolution_y = 600
mat = bpy.data.materials.new('BlueClay')
mat.use_nodes = True
shader = mat.node_tree.nodes.get('Principled BSDF')
shader.inputs['Base Color'].default_value = (.14,.35,.62,1)
shader.inputs['Roughness'].default_value = .65
cd = bpy.data.cameras.new('CommonCamera')
cd.type = 'ORTHO'
cd.ortho_scale = audit['ortho_scale']
cam = bpy.data.objects.new('CommonCamera',cd)
s.collection.objects.link(cam)
s.camera = cam
o = bpy.data.objects.new('Diagnostic',bpy.data.meshes.new('Diagnostic'))
s.collection.objects.link(o)
visibility = {}
for view, direction in audit['views'].items():
    direction = Vector(direction).normalized()
    cam.location = center+direction*extent*4
    cam.rotation_euler = (-direction).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()
    inverse = np.array(cam.matrix_world.inverted())
    visibility[view] = {}
    for method in ['tracked','independent']:
        folder = P/f'render-{method}-{view}'
        folder.mkdir(exist_ok=True)
        bounds = []
        for i in range(31):
            v,f = (raw[i],faces) if method == 'tracked' else independent[i]
            cv = v@inverse[:3,:3].T+inverse[:3,3]
            nx = abs(cv[:,0])/(cd.ortho_scale/2)
            ny = abs(cv[:,1])/(cd.ortho_scale*600/720/2)
            bounds.append(float(max(nx.max(),ny.max())))
            assert bounds[-1] < 1, (method, view, i, 'Candidate clipped; use a new common camera for all methods')
            dest = folder/f'{i:04d}.png'
            if dest.exists():
                continue
            if i < 16 or method == 'independent':
                if method == 'tracked':
                    identical = np.array_equal(v, baseline_raw[i])
                    old_method = 'tracked'
                else:
                    old_shape = np.load(B/f'independent/{i:04d}.npz')
                    used, inv = np.unique(old_shape['faces'], return_inverse=True)
                    identical = np.array_equal(v, old_shape['vertices'][used]) and np.array_equal(f, inv.reshape(old_shape['faces'].shape))
                    old_method = 'independent'
                if identical:
                    shutil.copy2(B/f'render-{old_method}-{view}/{i:04d}.png', dest)
                    continue
            mesh = bpy.data.meshes.new('Diagnostic')
            mesh.from_pydata(v.tolist(),[],f.tolist())
            mesh.update()
            mesh.materials.append(mat)
            for poly in mesh.polygons:
                poly.use_smooth = True
            old = o.data
            o.data = mesh
            bpy.data.meshes.remove(old)
            s.render.filepath = str(dest)
            bpy.ops.render.render(write_still=True)
        visibility[view][method] = bounds
(P/'render-audit.json').write_text(json.dumps(dict(
    frames=31,fps=6,views=audit['views'],bounds=audit['bounds'],ortho_scale=cd.ortho_scale,
    baseline_render_source=str(B),candidate_screen_bound_fractions=visibility,
    early_render_reuse='Identical geometry copied from baseline only after exact vertex/face equality; same frozen cameras/materials.',
    geometry='All triangles retained; unused extraction vertices omitted. No smoothing, realignment or per-frame scale.',
    representation='Unrigged raw recovery and independent diagnostic meshes.'),indent=2)+'\n')
