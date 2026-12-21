"""Fixed-view direct reconstructions; reuse matched baseline cameras."""
from pathlib import Path
import json
import sys
import numpy as np
import bpy
from mathutils import Vector

R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights

P=R/'experiments/out/dog_turn_hop_pose_anchor'
B=R/'experiments/out/dog_turn_hop_latent_shapes'
pr=json.loads((P/'protocol.json').read_text())
audit=json.loads((B/'render-audit.json').read_text())
shapes={}
for name, path in [('direct', P/'checkpoint/direct17.npz'), ('aligned', P/'aligned17.npz'), ('roundtrip', P/'roundtrip17.npz')]:
    if not path.exists():
        continue
    a=np.load(path)
    used,inv=np.unique(a['faces'],return_inverse=True)
    shapes[name]=(a['vertices'][used],inv.reshape(a['faces'].shape))
lo,hi=np.asarray(audit['bounds'])
center=Vector(((lo+hi)/2).tolist())
extent=float(np.max(hi-lo))
reset_scene()
setup_world((.63,.68,.75))
setup_render(720,16)
add_lights()
s=bpy.context.scene
s.render.resolution_y=600
mat=bpy.data.materials.new('BlueClay')
mat.use_nodes=True
p=mat.node_tree.nodes.get('Principled BSDF')
p.inputs['Base Color'].default_value=(.14,.35,.62,1)
p.inputs['Roughness'].default_value=.65
cd=bpy.data.cameras.new('CommonCamera')
cd.type='ORTHO'
cd.ortho_scale=audit['ortho_scale']
cam=bpy.data.objects.new('CommonCamera',cd)
s.collection.objects.link(cam)
s.camera=cam
obj=bpy.data.objects.new('Diagnostic',bpy.data.meshes.new('Diagnostic'))
s.collection.objects.link(obj)
bounds={}
for view,direction in audit['views'].items():
    d=Vector(direction).normalized()
    cam.location=center+d*extent*4
    cam.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()
    inv=np.array(cam.matrix_world.inverted())
    folder=P/f'render-preflight-{view}'
    folder.mkdir(exist_ok=True)
    bounds[view]={}
    for i,(v,f) in shapes.items():
        cv=v@inv[:3,:3].T+inv[:3,3]
        frac=float(max((abs(cv[:,0])/(cd.ortho_scale/2)).max(),(abs(cv[:,1])/(cd.ortho_scale*600/720/2)).max()))
        assert frac<1,(view,i,'Clipping: change common cameras for all methods before interpreting')
        bounds[view][i]=frac
        mesh=bpy.data.meshes.new('Diagnostic')
        mesh.from_pydata(v.tolist(),[],f.tolist())
        mesh.update()
        mesh.materials.append(mat)
        for poly in mesh.polygons:
            poly.use_smooth=True
        old=obj.data
        obj.data=mesh
        bpy.data.meshes.remove(old)
        s.render.filepath=str(folder/f'{i}.png')
        bpy.ops.render.render(write_still=True)
(P/'preflight-render-audit.json').write_text(json.dumps(dict(shapes=list(shapes),views=audit['views'],
    screen_bound_fractions=bounds,ortho_scale=cd.ortho_scale,baseline_camera_bounds=audit['bounds'],
    geometry='All triangles, omit only unreferenced extraction vertices. Direct is original; aligned is one recorded similarity transform; roundtrip is encoded/decoded aligned mesh. No filtering or cleanup.',
    representation='Separate static reconstructed poses, no temporal correspondence or rig.'),indent=2)+'\n')
