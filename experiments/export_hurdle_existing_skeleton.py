"""Actual SkinTokens armature playback, frozen dense comparison, skeletal GLB export."""
from pathlib import Path
import sys,json,hashlib
import bpy,numpy as np
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights,import_glb,mesh_objects
from animagic.rig import load_rig
BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_landing_repair';OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_landing_rig';FIT=OUT/(sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'fit')
r=load_rig(OUT/'rig_data.npz');motion=np.load(FIT/'motion.npz');surface=np.load(FIT/'evaluated.npz');target=surface['target'];expected=surface['vertices']
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);s=bpy.context.scene;s.render.resolution_y=600;fps=float(json.loads((BASE/'input-provenance.json').read_text())['output_fps']);assert abs(fps-round(fps))<1e-8;s.render.fps=int(round(fps));s.render.fps_base=1
add_lights();objs=import_glb(ROOT/'experiments/out/dog_actionmesh/skintokens/raw_transfer.glb');arm=next(o for o in objs if o.type=='ARMATURE');meshes=mesh_objects(objs);assert len(meshes)==1;o=meshes[0];assert o.data.shape_keys is None;arm.animation_data_clear()
# Apply only the frozen, index-matched corrected skin to the original imported mesh.
assert len(o.data.vertices)==len(r.weights)
for g in list(o.vertex_groups):
 if g.name in r.bone_names:o.vertex_groups.remove(g)
for j,n in enumerate(r.bone_names):
 g=o.vertex_groups.new(name=n)
 for i in np.flatnonzero(r.weights[:,j]>0):g.add([int(i)],float(r.weights[i,j]),'REPLACE')
rest=[np.array(arm.data.bones[n].matrix_local) for n in r.bone_names];reference=o.copy();reference.data=o.data.copy();reference.parent=None;reference.matrix_world=Matrix.Identity(4);reference.modifiers.clear();s.collection.objects.link(reference)
for obj in [o,reference]:
 if obj.data.has_custom_normals:obj.data.normals_split_custom_set(np.zeros((len(obj.data.loops),3)).tolist())
reference.name='Frozen dense reference';arm.show_in_front=True;arm.data.display_type='OCTAHEDRAL'
last={};actual=[];maxerror=0
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
for i in range(31):
 s.frame_set(i+1)
 for j,n in enumerate(r.bone_names):
  M=np.eye(4);M[:3,:3]=motion['R'][i,j]@rest[j][:3,:3];M[:3,3]=motion['position'][i,j];arm.pose.bones[n].matrix=Matrix(M.tolist());bpy.context.view_layer.update()
 for n in r.bone_names:
  pb=arm.pose.bones[n]
  if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
  last[n]=pb.rotation_quaternion.copy()
  for channel in ['location','rotation_quaternion','scale']:pb.keyframe_insert(channel,frame=i+1,group=n)
 dg=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dg);m=ev.to_mesh();coords=np.array([ev.matrix_world@v.co for v in m.vertices]);ev.to_mesh_clear();assert coords.shape==expected[i].shape
 actual.append(coords);maxerror=max(maxerror,float(np.linalg.norm(coords-expected[i],axis=1).max()))
assert maxerror<1e-5,f'Skin evaluation mismatch: {maxerror}'
arm.animation_data.action.name='SkinTokens dog - fit to repaired hurdle'
for layer in arm.animation_data.action.layers:
 for strip in layer.strips:
  for bag in strip.channelbags:
   for curve in bag.fcurves:
    for key in curve.keyframe_points:key.interpolation='LINEAR'
s.frame_start=1;s.frame_end=31;s.frame_set(1)

# Save all quarter-key samples before export for an interpolation-aware roundtrip.
subframes=[]
for i in range(121):
 frame=1+i/4;s.frame_set(int(frame),subframe=frame-int(frame));dg=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dg);me=ev.to_mesh();subframes.append(np.array([ev.matrix_world@p.co for p in me.vertices]));ev.to_mesh_clear()
np.save(FIT/'export-reference24.npy',np.array(subframes))
if '--bake-fps' in sys.argv:
 bake_fps=int(sys.argv[sys.argv.index('--bake-fps')+1]);assert bake_fps%6==0 and bake_fps>=24
 # A fixed dense export budget also checks inter-key playback at 60fps in Godot.
 # This only resamples the existing bone curves; it does not refit or smooth motion.
 engine_reference=[]
 for i in range(301):
  frame=1+i/10;s.frame_set(int(frame),subframe=frame-int(frame));dg=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dg);me=ev.to_mesh();engine_reference.append(np.array([ev.matrix_world@p.co for p in me.vertices],dtype=np.float32));ev.to_mesh_clear()
 np.save(FIT/'export-reference60.npy',np.array(engine_reference))
 for layer in arm.animation_data.action.layers:
  for strip in layer.strips:
   for bag in strip.channelbags:
    for curve in bag.fcurves:
     for key in curve.keyframe_points:
      key.co.x=1+(key.co.x-1)*(bake_fps/6)
     curve.update()
 s.render.fps=bake_fps;s.frame_end=5*bake_fps+1
bpy.data.objects.remove(reference,do_unlink=True);o.hide_render=False;s.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(FIT/'dog-skintokens-hurdle.blend'))
bpy.ops.object.select_all(action='DESELECT');arm.select_set(True);o.select_set(True);bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(FIT/'dog-skintokens-hurdle.glb'),export_format='GLB',use_selection=True,export_animations=True,export_skins=True,export_morph=False,export_frame_range=True,export_force_sampling=True,export_anim_slide_to_zero=True,export_all_influences=True,export_optimize_animation_size=False)
np.save(FIT/'export-reference.npy',np.array(actual))
(FIT/'render-review.json').write_text(json.dumps(dict(blender_skin_vs_fit_max_error=maxerror,native_frames=31,native_fps=fps,export_fps=s.render.fps,export_samples=s.frame_end,bones=len(r.bone_names),mesh_vertices=len(o.data.vertices),triangles=sum(len(p.vertices)-2 for p in o.data.polygons),morphs=0,skin='Existing generated SkinTokens skeleton and corrected dog binding; new full-body hurdle fit',limitations='Export candidate; surface fidelity gate failed. Not visually or engine qualified yet.'),indent=2)+'\n')
print('SKIN_EXPORT_MATCH',maxerror,flush=True)
