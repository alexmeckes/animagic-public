"""Independent authored run on exactly the skin used by the rejected reconstruction."""
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont
from animagic import bvh
from animagic.rig import load_rig
from animagic.config import Settings
from animagic.stages.fit import build_bvh
from animagic.stages.cleanup import motion_vertices
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export,sha256
from experiments.preserve_salvage_mesh import preserve
from experiments.preview_salvage_running_mesh import restore_unlit_material
from experiments.render_salvage_authored import render

OUT=Path('experiments/out/salvage_run_control')
OLD=Path('experiments/out/salvage_run_pilot/running_mesh_preview')


def align(a,b):
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b)
    cross=np.cross(a,b);length=np.linalg.norm(cross)
    if length<1e-8:
        if a@b<0: raise ValueError('Antiparallel rest directions need explicit roll')
        return np.eye(3)
    return Rotation.from_rotvec(cross/length*np.arctan2(length,a@b)).as_matrix()


def main():
    ref=np.load(OUT/'reference/source_motion.npz');names=list(ref['names'])
    si={n.split(':')[-1]:i for i,n in enumerate(names)}
    rig=load_rig(OLD/'rig_data.npz');ti={n:i for i,n in enumerate(rig.bone_names)}
    T=len(ref['R']);fps=float(ref['fps'])
    left=ref['heads'][si['LeftUpLeg']]-ref['heads'][si['RightUpLeg']]
    left[2]=0;left/=np.linalg.norm(left);up=np.array([0.,0.,1.])
    source_basis=np.stack([left,np.cross(up,left),up],axis=1)
    Q=source_basis.T
    source_R=Rotation.from_matrix(ref['R'].reshape(-1,3,3)).as_matrix().reshape(ref['R'].shape)
    world_R=Q@source_R@Q.T;source_P=ref['P']@Q.T;source_heads=ref['heads']@Q.T
    direct={'Hip':'Hips','Waist':'Spine','Spine01':'Spine1','Spine02':'Spine2','Head':'Head'}
    segments=[]
    for s,full in [('L','Left'),('R','Right')]:
        direct.update({s+'_Clavicle':full+'Shoulder',s+'_Foot':full+'Foot',s+'_HandRepair':full+'Hand'})
        for a,b,sa,sb in [('Thigh','Calf','UpLeg','Leg'),('Calf','Foot','Leg','Foot'),
                           ('Upperarm','ForearmRepair','Arm','ForeArm'),('ForearmRepair','HandRepair','ForeArm','Hand')]:
            segments.append((s+'_'+a,s+'_'+b,full+sa,full+sb))
    rotations={ti[t]:world_R[:,si[s]] for t,s in direct.items()}
    for a,b,sa,sb in segments:
        correction=align(rig.heads[ti[b]]-rig.heads[ti[a]],source_heads[si[sb]]-source_heads[si[sa]])
        rotations[ti[a]]=world_R[:,si[sa]]@correction
    R=[];P=[]
    source_leg=np.mean([sum(np.linalg.norm(source_heads[si[s+b]]-source_heads[si[s+a]]) for a,b in [('UpLeg','Leg'),('Leg','Foot')]) for s in ['Left','Right']])
    target_leg=np.mean([sum(np.linalg.norm(rig.heads[ti[s+'_'+b]]-rig.heads[ti[s+'_'+a]]) for a,b in [('Thigh','Calf'),('Calf','Foot')]) for s in 'LR'])
    scale=float(target_leg/source_leg)
    hip=source_P[:,si['Hips']];root=(hip-source_heads[si['Hips']])*scale
    root[:,:2]=(hip[:,:2]-np.mean(hip[:,:2],axis=0))*scale
    for i,parent in enumerate(rig.parents):
        R.append(rotations.get(i,np.tile(np.eye(3),(T,1,1)) if parent<0 else R[parent]))
        P.append(np.tile(rig.heads[i],(T,1))+root if parent<0 else P[parent]+np.einsum('tij,j->ti',R[parent],rig.heads[i]-rig.heads[parent]))
    R=np.stack(R,1);P=np.stack(P,1)
    # One constant registration against rigid boots, never per-frame floor clamping.
    lows=[]
    for s in 'LR':
        bone=ti[s+'_Foot'];ids=rig.weights[:,bone]>.7
        assert ids.sum()>10
        points=np.einsum('tij,vj->tvi',R[:,bone],rig.verts_arm[ids]-rig.heads[bone])+P[:,bone,None]
        lows.append(points[:,:,2].min(1))
    lift=-float(np.percentile(np.min(lows,axis=0),10));P[:,:,2]+=lift
    errors={};angles={}
    for a,b,sa,sb in segments:
        actual=P[:,ti[b]]-P[:,ti[a]];desired=source_P[:,si[sb]]-source_P[:,si[sa]]
        actual/=np.linalg.norm(actual,axis=1,keepdims=True);desired/=np.linalg.norm(desired,axis=1,keepdims=True)
        errors[a]=float(np.rad2deg(np.arccos(np.clip(np.sum(actual*desired,axis=1),-1,1))).max())
    assert max(errors.values())<.02,errors
    for s in 'LR':
        upper=P[:,ti[s+'_Calf']]-P[:,ti[s+'_Thigh']];lower=P[:,ti[s+'_Foot']]-P[:,ti[s+'_Calf']]
        angles[s]=float(np.rad2deg(np.arccos(np.clip(np.sum(upper*lower,axis=1)/np.linalg.norm(upper,axis=1)/np.linalg.norm(lower,axis=1),-1,1))).max())
    for name in ['rigged.glb','rig_data.npz']:shutil.copy2(OLD/name,OUT/name)
    np.savez_compressed(OUT/'motion.npz',R=R,t=P-rig.heads,fps=fps)
    bvh.write(build_bvh(rig,R,P-rig.heads,fps),OUT/'run.bvh')
    result=export_skeletal(Settings(),OUT/'rigged.glb',OUT/'run.bvh',OUT,preview=False,bake_npz=OUT/'bake.npz',log_dir=OUT)
    assert result['mapped_bones']==rig.n_bones
    restore_unlit_material(OUT/'rigged.glb',OUT/'animated.glb');preserve(OUT/'rigged.glb',OUT/'animated.glb')
    quality=check_export(Settings(),OUT/'rig_data.npz',{'glb':str(OUT/'animated.glb')},OUT/'quality',
                         frames=T,fps=fps,playback=None,expected=OUT/'bake.npz',first_frame=1)
    report=dict(status='diagnostic_control_needs_review',source_url='https://github.com/mrdoob/three.js/blob/dev/examples/models/gltf/Soldier.glb',
        hashes={str(p):sha256(p) for p in [OUT/'reference/Soldier.glb',OUT/'reference/source_motion.npz',OUT/'rigged.glb',OUT/'rig_data.npz',OUT/'motion.npz',OUT/'animated.glb']},
        same_skin_as_reconstruction=sha256(OUT/'rigged.glb')==sha256(OLD/'rigged.glb'),
        period_seconds=float(ref['period_frames']/fps),retarget_scale=scale,constant_ground_registration=lift,
        segment_direction_error_degrees=errors,knee_peak_degrees=angles,quality_report=quality['report'],
        assumptions=['Authored native timing; no video fitting or motion optimization.',
                     'Source limb directions transferred with rest-axis corrections and target bone lengths.',
                     'Source foot global delta rotations retained; foot-contact adaptation is not solved.',
                     'Hip displacement scaled by leg-length ratio; horizontal motion centered; one constant floor registration.',
                     'Different proportions can cause contacts and body clearance conflicts; retargeting is not target ground truth.'])
    (OUT/'control.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['period_seconds','segment_direction_error_degrees','knee_peak_degrees','constant_ground_registration']},indent=2),flush=True)
    review=OUT/'review';review.mkdir(exist_ok=True)
    for view in ['front','side_high','opposite']:
        render(OUT/'animated.glb',OUT/'quality/glb_reimport.npz',view,review/f'{view}.mp4',['--first-frame','1'])
        assert json.loads((review/f'{view}.camera.json').read_text())==json.loads((OLD/'review'/f'{view}.camera.json').read_text())
        print('Rendered',view,flush=True)
    labels=Image.new('RGBA',(1024,648),(0,0,0,0));draw=ImageDraw.Draw(labels)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    for i,label in enumerate(['Reconstruction / front','Independent run / front','Reconstruction / side','Independent run / side']):
        x,y=i%2*512,i//2*324;draw.rectangle((x,y,x+511,y+35),fill='#19202a');draw.text((x+10,y+8),label,font=font,fill='white')
    labels.save(review/'labels.png')
    cmd=['ffmpeg','-v','error','-y']
    for p in [OLD/'review/front.mp4',review/'front.mp4',OLD/'review/side_high.mp4',review/'side_high.mp4']:cmd+=['-i',str(p)]
    filters=';'.join(f'[{i}:v]pad=512:324:0:36[v{i}]' for i in range(4))
    filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    subprocess.run(cmd+['-i',str(review/'labels.png'),'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(review/'comparison.mp4')],check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'comparison.mp4'),'-vf','setpts=2*PTS','-r','24','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(review/'comparison_half_speed.mp4')],check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'comparison.mp4'),'-vf',r'select=not(mod(n\,3)),scale=640:405,tile=2x3','-frames:v','1',str(review/'sheet.png')],check=True)


if __name__=='__main__':main()
