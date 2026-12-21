"""Known neutral-pose errors by stage, joint and camera coordinate."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from experiments.salvage_neutral_recovery import OUT,CHAR,IMAGE
from experiments.salvage_goofy_fall import dump,sha


def main():
    stages=json.loads((OUT/'stages.json').read_text());z=np.load(stages['decode']['motion']);oracle=np.load(OUT/'oracle/motion.npz');r=load_rig(CHAR/'rig/rig_data.npz');inp=np.load(stages['inputs']['rig_input'])
    truth=r.heads;A=inp['A'];coeff=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);report={}
    neutral_lbs=coeff.sum(1)+r.weights@truth
    lateral=r.heads[1]-r.heads[5];lateral[2]=0;lateral/=np.linalg.norm(lateral)
    forward=(r.heads[4]-r.heads[3])+(r.heads[8]-r.heads[7]);forward[2]=0;forward/=np.linalg.norm(forward)
    def tilt(p):
        axis=p[:,17]-p[:,0]
        return np.degrees(np.arctan2(np.stack([axis@lateral,axis@forward],-1),axis[:,2,None]))
    neutral_tilt=tilt(truth[None])[0]
    for name,positions,rotations in [('inferred',z['inferred_position'],None),('learned',z['learned_position'],z['learned_R']),('geometric',z['position'],z['R']),('exact_joint_control',oracle['position'],oracle['R'])]:
        err=positions-truth;length=np.linalg.norm(err,axis=-1);camera=err@A.T;angles=tilt(positions)-neutral_tilt
        row=dict(mean_joint_error=float(length.mean()),max_joint_error=float(length.max()),first_frame_mean_error=float(length[0].mean()),
            mean_abs_camera_xyz_error=np.abs(camera).mean((0,1)).tolist(),
            per_joint={n:dict(mean=float(length[:,j].mean()),max=float(length[:,j].max())) for j,n in enumerate(r.bone_names)},
            head_to_hip_tilt_error_deg=dict(lateral_mean=float(angles[:,0].mean()),forward_mean=float(angles[:,1].mean()),lateral_abs_max=float(abs(angles[:,0]).max()),forward_abs_max=float(abs(angles[:,1]).max())),
            static_joint_motion_range_max=float(np.linalg.norm(np.ptp(positions,axis=0),axis=-1).max()))
        if rotations is not None:
            vertices=np.einsum('tjab,njb->tna',rotations,coeff)+np.einsum('nj,tja->tna',r.weights,positions)
            e=np.linalg.norm(vertices-r.verts_arm,axis=-1)
            row.update(mesh_mean_error=float(e.mean()),mesh_max_error=float(e.max()),rotation_error_deg_mean=float(np.degrees(Rotation.from_matrix(rotations.reshape(-1,3,3)).magnitude()).mean()))
            row['mesh_max_error_vs_neutral_lbs']=float(np.linalg.norm(vertices-neutral_lbs,axis=-1).max())
            row['per_joint_rotation_error_deg']={n:float(np.degrees(Rotation.from_matrix(rotations[:,j]).magnitude()).mean()) for j,n in enumerate(r.bone_names)}
            np.savez_compressed(OUT/(name+'.npz'),position=positions,R=rotations,fps=float(z['fps']))
        report[name]=row
    np.savez_compressed(OUT/'truth.npz',position=np.repeat(truth[None],64,0),R=np.tile(np.eye(3),(64,len(truth),1,1)),fps=float(z['fps']))
    cap=cv2.VideoCapture(str(OUT/'reference.mkv'));original=cv2.imread(str(IMAGE));count=0;maxdiff=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        maxdiff=max(maxdiff,int(np.abs(frame.astype(int)-original.astype(int)).max()));count+=1
    cap.release();assert count==120 and maxdiff==0
    assert report['exact_joint_control']['max_joint_error']<1e-10
    assert report['exact_joint_control']['mesh_max_error_vs_neutral_lbs']<1e-9
    features=np.load(stages['features']['image_features'])['video']
    checks=dict(source_decoded_frames=count,source_pixel_difference_max=maxdiff,static_feature_difference_max=float(abs(features-features[0]).max()),
        oracle_source='Rest heads transformed with exact source camera/scale. No predicted positions used.',
        neutral_tilt_in_rest_heading=neutral_tilt.tolist(),neutral_lbs_vs_stored_mesh_max=float(np.linalg.norm(neutral_lbs-r.verts_arm,axis=-1).max()),weight_sum_error_max=float(abs(r.weights.sum(1)-1).max()),limitations=['Static neutral calibration case; no dynamic or unseen-pose generalization.', 'Upstream errors can include foreground/crop, image representation and pose model.', 'Learned output in exact-joint decode file is copied from real prediction and is not an oracle learned-rotation test.', 'Original oracle mesh assertion compared against stored vertices below float32 binding precision; compare against the same neutral LBS, retaining both errors. No motion or inference rerun.'])
    dump(OUT/'metrics.json',report);dump(OUT/'validation.json',checks)
    # Root-relative orthographic skeleton overlay; camera perspective is not fitted.
    clouds=[truth[None],z['inferred_position'],z['position'],oracle['position']]
    sheet=Image.new('RGB',(1280,400),'white');d=ImageDraw.Draw(sheet)
    extent=np.ptp((truth-truth[0])@A.T,axis=0)[:2].max()*1.25
    neutral=(truth-truth[0])@A.T;center=(neutral[:,:2].min(0)+neutral[:,:2].max(0))/2
    for col,(name,p) in enumerate(zip(['Known neutral','Inferred joints','Geometric decoder','Exact-joint control'],clouds)):
        d.text((col*320+8,8),name+' | frame 0',fill='black')
        for cloud,color,width in [(truth,'#BBBBBB',5),(p[0],'#206CC2',3)]:
            xy=(((cloud-truth[0])@A.T)[:,:2]-center)/extent*[280,-280]+[col*320+160,215]
            for j,parent in enumerate(r.parents):
                if parent>=0:d.line([tuple(xy[parent]),tuple(xy[j])],fill=color,width=width)
    d.text((8,380),'Grey: exact rest joints. Blue: recovered joints. Root-relative camera plane; depth assessed numerically.',fill='black')
    sheet.save(OUT/'skeleton-comparison.jpg')
    print(json.dumps({k:{a:b for a,b in v.items() if a not in ['per_joint','per_joint_rotation_error_deg']} for k,v in report.items()},indent=2))


if __name__=='__main__':main()
