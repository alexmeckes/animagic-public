"""Render the actual calibrated SkinTokens armature for the known-pose control."""
from pathlib import Path
import json,sys
import bpy,numpy as np
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from animagic.rig import load_rig
from _common import setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_crouch_control';CAL=ROOT/'experiments/out/dog_skintokens_calibration'
r=load_rig(CAL/'rig_data.npz')
variants=(['truth'] if '--truth' in sys.argv else ['limb_observations'] if '--limb' in sys.argv
          else ['original_bounds','front_elbow_bounds'])
bpy.ops.wm.open_mainfile(filepath=str(CAL/'calibrated-rig.blend'))
s=bpy.context.scene;arm=next(o for o in s.objects if o.type=='ARMATURE');obj=next(o for o in s.objects if o.type=='MESH')
arm.animation_data_clear();setup_world((.24,.29,.36));setup_render(1156,16);s.render.resolution_y=917;add_lights()
cd=bpy.data.cameras.new('Known camera');cd.type='ORTHO';cam=bpy.data.objects.new('Known camera',cd);s.collection.objects.link(cam);s.camera=cam
c=json.loads((CAL/'hop/orientation/camera.json').read_text());reg=json.loads((CAL/'hop/orientation/registration.json').read_text())
mat=np.array(c['matrix']);right=mat[0];up=-mat[1];back=np.cross(right,up)
center=(np.array([578,458.5])-c['shift'])/c['scale'];center=(center@mat-np.array(reg['offset']))/reg['scale']
rest=[np.array(arm.data.bones[n].matrix_local) for n in r.bone_names]
for variant in variants:
    folder=OUT/variant;folder.mkdir(exist_ok=True)
    motion=np.load(OUT/'truth.npz') if variant=='truth' else np.load(folder/'orientation/motion.npz')
    expected=motion['vertices'] if variant=='truth' else np.load(folder/'orientation/evaluated.npz')['vertices']
    errors=[];skeleton={}
    for view in ['source','quarter','opposite']:
        if view=='source':rr,uu,bb=right,up,back;cc=center;cd.ortho_scale=1156/c['scale']/reg['scale']
        else:
            bb=np.array([1.,-.65,.28]) if view=='quarter' else np.array([-1.,-.65,.28]);bb/=np.linalg.norm(bb)
            rr=np.cross([0,0,1],bb);rr/=np.linalg.norm(rr);uu=np.cross(bb,rr);cc=np.array([0,0,.27]);cd.ortho_scale=1.08
        matrix=np.eye(4);matrix[:3,:3]=np.stack([rr,uu,bb],1);matrix[:3,3]=cc+bb*5;cam.matrix_world=Matrix(matrix.tolist())
        render=folder/f'render-{view}';render.mkdir(exist_ok=False);skeleton[view]={}
        for frame in range(5):
            for j,n in enumerate(r.bone_names):
                m=np.eye(4);m[:3,:3]=motion['R'][frame,j]@rest[j][:3,:3];m[:3,3]=motion['position'][frame,j]
                arm.pose.bones[n].matrix=Matrix(m.tolist());bpy.context.view_layer.update()
            ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh();v=np.array([ev.matrix_world@x.co for x in me.vertices]);ev.to_mesh_clear()
            error=float(np.linalg.norm(v-expected[frame],axis=1).max());errors.append(error);assert error<1e-5
            rows=[]
            for pb in arm.pose.bones:
                xy=world_to_camera_view(s,cam,arm.matrix_world@pb.head)
                rows.append(dict(name=pb.name,parent=pb.parent.name if pb.parent else None,point=[float(xy.x)*1156,(1-float(xy.y))*917]))
            skeleton[view][str(frame)]=rows
            s.render.filepath=str(render/f'{frame:04d}.png');bpy.ops.render.render(write_still=True)
    (folder/'render-check.json').write_text(json.dumps(dict(maximum_skin_error=max(errors),actual_armature=True,views=['source','quarter','opposite'],frames=5,export_or_engine_test=False),indent=2)+'\n')
    (folder/'skeleton-projections.json').write_text(json.dumps(skeleton)+'\n')
