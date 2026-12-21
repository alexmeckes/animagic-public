"""Truth and recovered geometry share fixed world-space review cameras."""
from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Vector

R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
P=R/'experiments/out/dog_camera_angle'
diagnostic='--opening-axis-diagnostic' in sys.argv
suffix='-opening-axis-diagnostic' if diagnostic else ''
prefix='render-opening-axis' if diagnostic else 'render'
truth=np.load(P/'truth.npz')
data={'truth':(truth['vertices'],truth['faces'])}
for name in ['side','quarter']:
    a=np.load(P/name/f'aligned-recovery{suffix}.npz');data[name]=(a['vertices'],a['faces'])
lo=np.min([v.min((0,1)) for v,f in data.values()],axis=0)
hi=np.max([v.max((0,1)) for v,f in data.values()],axis=0)
center=Vector(((lo+hi)/2).tolist());extent=float(np.max(hi-lo))
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);add_lights()
scene=bpy.context.scene;scene.render.resolution_y=600
camera_data=bpy.data.cameras.new('Shared world-space review camera');camera_data.type='ORTHO';camera_data.ortho_scale=extent*1.7
camera=bpy.data.objects.new('Shared review camera',camera_data);scene.collection.objects.link(camera);scene.camera=camera
materials={}
for name,color in [('truth',(.40,.27,.13,1)),('recovery',(.14,.35,.62,1))]:
    mat=bpy.data.materials.new(name);mat.use_nodes=True
    shader=mat.node_tree.nodes.get('Principled BSDF');shader.inputs['Base Color'].default_value=color;shader.inputs['Roughness'].default_value=.65
    materials[name]=mat
views={'side':[1,0,.18],'opposite':[-1,0,.18],'quarter':[1,-.7,.35]}
bounds={}
for name,(v,f) in data.items():
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(v[0].tolist(),[],f.tolist());mesh.update()
    obj=bpy.data.objects.new(name,mesh);scene.collection.objects.link(obj);mesh.materials.append(materials['truth' if name=='truth' else 'recovery'])
    for poly in mesh.polygons:poly.use_smooth=True
    bounds[name]={}
    for view,direction in views.items():
        d=Vector(direction).normalized();camera.location=center+d*extent*4;camera.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
        inverse=np.asarray(camera.matrix_world.inverted());folder=P/f'{prefix}-{name}-{view}';folder.mkdir(exist_ok=False)
        bounds[name][view]=[]
        for i,points in enumerate(v):
            cv=points@inverse[:3,:3].T+inverse[:3,3]
            fraction=float(max(np.max(abs(cv[:,0]))/(camera_data.ortho_scale/2),np.max(abs(cv[:,1]))/(camera_data.ortho_scale*600/720/2)))
            assert fraction<1
            bounds[name][view].append(fraction)
            mesh.vertices.foreach_set('co',points.astype(np.float32).ravel());mesh.update()
            scene.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(obj,do_unlink=True)
(P/f'render-audit{suffix}.json').write_text(json.dumps(dict(views=views,frames=31,fps=6,center=list(center),ortho_scale=camera_data.ortho_scale,
    posthoc_opening_axis_diagnostic=diagnostic,
    screen_bound_fractions=bounds,geometry='One initial registration percase only. Full original triangles, no centering, dynamic rotation, smoothing, shape repair or filtering.',
    representation='Known mesh motion and raw ActionMesh recoveries; no newly rigged asset.'),indent=2)+'\n')
