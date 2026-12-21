"""Inspect native ActionMesh surfaces; preserve frame timing and shape-key export."""
from pathlib import Path
import sys,json,argparse
import numpy as np
import bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_actionmesh_jump'
parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true');args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
v=np.load(OUT/'output/deformations_vertices.npy');f=np.load(OUT/'output/deformations_faces.npy');assert len(v)==31 and np.isfinite(v).all()
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);s=bpy.context.scene;s.render.resolution_y=600;fps=float(json.loads((OUT/'input-provenance.json').read_text())['output_fps']);assert abs(fps-round(fps))<1e-8;s.render.fps=int(round(fps));s.render.fps_base=1
add_lights();mesh=bpy.data.meshes.new('ActionMeshSurface');mesh.from_pydata(v[0].tolist(),[],f.tolist());mesh.update();obj=bpy.data.objects.new('Recovered dog - surface animation',mesh);s.collection.objects.link(obj)
mat=bpy.data.materials.new('Blue clay');mat.diffuse_color=(.14,.35,.62,1);mat.use_nodes=True;p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=mat.diffuse_color;p.inputs['Roughness'].default_value=.65;obj.data.materials.append(mat)
for poly in mesh.polygons:poly.use_smooth=True
lo=v.min((0,1));hi=v.max((0,1));center=Vector(((lo+hi)/2).tolist());extent=float(np.max(hi-lo));camdata=bpy.data.cameras.new('Review');camdata.type='ORTHO';camdata.ortho_scale=extent*1.45;cam=bpy.data.objects.new('Review',camdata);s.collection.objects.link(cam);s.camera=cam
views={'x':(1,0,.18),'y':(0,1,.18),'minus_x':(-1,0,.18),'minus_y':(0,-1,.18)}
if args.preview:
    out=OUT/'orientation';out.mkdir(exist_ok=True)
    for name,direction in views.items():
        direction=Vector(direction).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(out/f'{name}.png');bpy.ops.render.render(write_still=True)
else:
    selected=json.loads((OUT/'view-review.json').read_text())['views']
    for name in selected:
        direction=Vector(views[name]).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();out=OUT/f'render-{name}';out.mkdir(exist_ok=False)
        for i,points in enumerate(v):
            mesh.vertices.foreach_set('co',points.astype(np.float32).ravel());mesh.update();s.render.filepath=str(out/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
    mesh.vertices.foreach_set('co',v[0].astype(np.float32).ravel());mesh.update();obj.shape_key_add(name='Basis')
    for i,points in enumerate(v):
        key=obj.shape_key_add(name=f'Frame_{i:02d}');key.data.foreach_set('co',points.astype(np.float32).ravel())
        for frame,value in [(max(1,i),0),(i+1,1),(min(31,i+2),0)]:
            if (i==0 and frame==1 and value==0) or (i==30 and frame==31 and value==0):continue
            key.value=value;key.keyframe_insert('value',frame=frame)
    action=mesh.shape_keys.animation_data.action;action.name='ActionMesh dog jump - morphs'
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for key in curve.keyframe_points:key.interpolation='LINEAR'
    s.frame_start=1;s.frame_end=31;s.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'dog-actionmesh.blend'))
    bpy.ops.object.select_all(action='DESELECT');obj.select_set(True);bpy.context.view_layer.objects.active=obj
    bpy.ops.export_scene.gltf(filepath=str(OUT/'dog-actionmesh.glb'),export_format='GLB',use_selection=True,export_animations=True,export_morph=True,export_morph_normal=False,export_morph_tangent=False,export_normals=False,export_frame_range=True,export_force_sampling=True,export_anim_slide_to_zero=True)
    (OUT/'render-audit.json').write_text(json.dumps(dict(frames=31,fps=float(json.loads((OUT/'input-provenance.json').read_text())['output_fps']),vertices=len(v[0]),triangles=len(f),views=selected,coordinate_conversion='Upstream save_deformation maps native XYZ to (-Z,X,Y); retained exactly',geometry='Native recovered positions; no per-frame stabilization, smoothing, skinning or bone fitting',representation='31 morph targets, fixed topology; not skeleton animation'),indent=2)+'\n')
