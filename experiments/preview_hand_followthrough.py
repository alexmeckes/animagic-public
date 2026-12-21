"""Review the saved native action at integer/half frames and render a wider view."""
import bpy,json,sys,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/salvage_hand_followthrough'
variant=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'candidate'
scene=bpy.context.scene;arm=next(o for o in scene.objects if o.type=='ARMATURE')
mesh=next(o for o in scene.objects if o.type=='MESH'and o.name!='DiagnosticGround')
rig=np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');names=json.loads(str(rig['bone_names']));parents=rig['parents']
reference=np.linalg.norm(rig['heads'][1:]-rig['heads'][parents[1:]],axis=-1)
z=np.load(OUT/(variant+'.npz'));maximum=0.;bone_error=0.;penetration=0.;max_midpoint_error=0.
for half in range(239):
    t=half/2;scene.frame_set(int(t)+1,subframe=t-int(t));bpy.context.view_layer.update()
    heads=np.array([list(arm.pose.bones[n].head)for n in names])
    bone_error=max(bone_error,float(abs(np.linalg.norm(heads[1:]-heads[parents[1:]],axis=-1)-reference).max()))
    if half%2==0:maximum=max(maximum,float(abs(heads-z['position'][half//2]).max()))
    else:max_midpoint_error=max(max_midpoint_error,float(np.linalg.norm(heads-(z['position'][half//2]+z['position'][half//2+1])/2,axis=-1).max()))
    obj=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get());data=obj.to_mesh();v=np.array([list(x.co)for x in data.vertices]);world=np.array(obj.matrix_world);v=v@world[:3,:3].T+world[:3,3];obj.to_mesh_clear()
    penetration=max(penetration,float(max(0,float(rig['verts_arm'][:,2].min())-v[:,2].min())))
assert maximum<1e-5 and bone_error<1e-5
scene.camera.data.lens=40
folder=OUT/('wide_'+variant);folder.mkdir(exist_ok=True)
for f in range(120):
    scene.frame_set(f+1);scene.render.filepath=str(folder/f'{f:04d}.png');bpy.ops.render.render(write_still=True)
(OUT/(variant+'-native-playback-audit.json')).write_text(json.dumps(dict(sampled_times='0..119 every0.5source frame, Blender action',integer_joint_max_error=maximum,bone_length_max_error=bone_error,full_mesh_penetration_max=penetration,
    max_half_frame_deviation_from_joint_linear_midpoint=max_midpoint_error,preview_lens_mm=40,scope='Saved .blend loaded separately; numeric subframe audit and wider rendered review. No engine/export qualification or continuous visual playback claim.'),indent=2)+'\n')
