"""Separate exact camera conversion from cross-topology pose-direction errors."""
from pathlib import Path
import json
import hashlib
import argparse
import numpy as np
from PIL import Image
import cv2

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/sam_calibration'
LABELS=['standing','reaching','prone']
# Explicit semantic mapping, not learned/fitted correspondences.
RIG=[13,19,14,20,15,21,1,5,2,6,3,7]
MHR=[5,6,7,8,62,41,9,10,11,12,13,14]
NAMES=['left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle']


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)


def angle(a,b):
    return np.degrees(np.arccos(np.clip(np.sum(unit(a)*unit(b),axis=-1),-1,1)))


def vectors(p):
    return np.stack([p[...,0,:]-p[...,1,:],p[...,6,:]-p[...,7,:],p[...,:2,:].mean(-2)-p[...,6:8,:].mean(-2),p[...,2,:]-p[...,0,:],p[...,3,:]-p[...,1,:],p[...,4,:]-p[...,2,:],p[...,5,:]-p[...,3,:],p[...,8,:]-p[...,6,:],p[...,9,:]-p[...,7,:],p[...,10,:]-p[...,8,:],p[...,11,:]-p[...,9,:]],axis=-2)


SEGMENTS=['shoulder_axis','hip_axis','torso','left_upperarm','right_upperarm','left_forearm','right_forearm','left_thigh','right_thigh','left_shin','right_shin']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pose',choices=LABELS);args=parser.parse_args()
    camera=json.loads((OUT/'camera.json').read_text())
    rotation=np.array(camera['matrix_world'])[:3,:3]
    truth=np.load(OUT/'truth.npz')['positions'][:,RIG]
    rows=[]
    for i,label in enumerate(LABELS):
        if args.pose and label != args.pose:continue
        folder=OUT/label/'output'
        files=sorted((folder/'raw/1').glob('*.npz'))
        assert len(files)==16
        raw=[dict(np.load(p)) for p in files]
        p=np.stack([z['pred_keypoints_3d'][MHR] for z in raw])
        assert np.isfinite(p).all()
        world=(p*[1,-1,-1])@rotation.T
        pred_vec=vectors(world);gt_vec=vectors(truth[i])
        raw_vec=vectors(p); gt_camera=(gt_vec@rotation)*[1,-1,-1]
        # Direction errors must be identical before and after coordinate conversion.
        error=angle(pred_vec,gt_vec)
        raw_error=angle(raw_vec,gt_camera)
        assert abs(error-raw_error).max()<.002
        torso_fit=[]; held_arm_error=[]; fit_rotations=[]
        for v in pred_vec:
            # Diagnostic camera-like rotation from torso/hip/shoulder only.
            # Arms are excluded, so residual arm error cannot be tuned away here.
            a=unit(v[:3]);b=unit(gt_vec[:3]);u,_,vt=np.linalg.svd(a.T@b)
            correction=np.diag([1,1,np.linalg.det(u@vt)])
            q=u@correction@vt
            fit_rotations.append(q)
            torso_fit.append(angle(v[:3]@q,gt_vec[:3]))
            held_arm_error.append(angle(v[3:7]@q,gt_vec[3:7]))
        # Dot products/internal segment angles are invariant to ANY camera rotation.
        relative_error={SEGMENTS[j]:np.abs(angle(pred_vec[:,j],pred_vec[:,2])-angle(gt_vec[j],gt_vec[2])).tolist() for j in range(3,7)}
        source_plane=angle(raw_vec[...,:2],gt_camera[...,:2])
        depth_difference=np.abs(unit(raw_vec)[...,2]-unit(gt_camera)[...,2])
        alpha=np.array(Image.open(OUT/(label+'.png')))[...,3]>128
        masks=[cv2.imread(str(folder/'masks'/f'{f:08d}.png'),0)>0 for f in range(16)]
        mask_iou=[float((m&alpha).sum()/np.maximum((m|alpha).sum(),1)) for m in masks]
        focal=np.array([float(z['focal_length']) for z in raw]);exact_focal=camera['K'][0][0]
        predicted_camera_points=p+np.stack([z['pred_cam_t'] for z in raw])[:,None,:]
        projected=predicted_camera_points[...,:2]/predicted_camera_points[...,2:]*focal[:,None,None]+[480,270]
        saved_2d=np.stack([z['pred_keypoints_2d'][MHR] for z in raw])
        self_projection_error=float(np.linalg.norm(projected-saved_2d,axis=-1).max())
        # Root-relative drift, normalized to the exact character torso length.
        root_relative=world-world[:,6:8].mean(1,keepdims=True)
        scale=np.linalg.norm(gt_vec[2])/np.median(np.linalg.norm(pred_vec[:,2],axis=-1))
        drift=np.linalg.norm((root_relative-root_relative[0])*scale,axis=-1)
        row=dict(pose=label,frames=16,segment_direction_error_deg={name:dict(median=float(np.median(error[:,j])),max=float(error[:,j].max())) for j,name in enumerate(SEGMENTS)},source_plane_direction_error_deg={name:float(np.median(source_plane[:,j])) for j,name in enumerate(SEGMENTS)},unit_direction_depth_difference={name:float(np.median(depth_difference[:,j])) for j,name in enumerate(SEGMENTS)},torso_truth_world_tilt_deg=float(angle(gt_vec[2],[0,0,1])),torso_pred_world_tilt_deg=np.asarray(angle(pred_vec[:,2],[0,0,1])).tolist(),torso_pred_camera_up_tilt_deg=np.asarray(angle(raw_vec[:,2],[0,-1,0])).tolist(),arm_to_torso_angle_error_deg=relative_error,diagnostic_torso_rotation_fit=dict(fit_axes_error_deg=np.asarray(torso_fit).tolist(),held_out_arm_error_deg=np.asarray(held_arm_error).tolist(),rotation=np.asarray(fit_rotations).tolist(),applied_to_output=False),mask_iou=mask_iou,focal_exact_pixels=exact_focal,focal_predicted_pixels=focal.tolist(),focal_relative_error_percent=((focal/exact_focal-1)*100).tolist(),root_relative_drift_scaled_to_character_max=float(drift.max()),scope='Rig joint centers vs MHR semantic landmarks: direction diagnostics, not exact cross-topology anatomical ground truth. Source-plane projected directions can be degenerate for foreshortened segments.')
        rows.append(row)
        row['saved_3d_to_2d_reprojection_max_pixels']=self_projection_error
    report=dict(rows=rows,semantic_mapping={name:dict(rig_index=r,MHR70_index=m) for name,r,m in zip(NAMES,RIG,MHR)},coordinate_checks=camera,scope='No pose correction, no target retargeting. Static image repeats test reconstruction and repeat stability, not dynamic motion or contacts.',artifact_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT/'truth.npz',OUT/'camera.json',Path(__file__)]})
    (OUT/(f'measurements-{args.pose}.json' if args.pose else 'measurements.json')).write_text(json.dumps(report,indent=2)+'\n')
    for r in rows:
        print(r['pose'],json.dumps(dict(torso=r['segment_direction_error_deg']['torso'],arms={n:r['segment_direction_error_deg'][n]['median'] for n in SEGMENTS[3:7]},after_rotation=np.median(r['diagnostic_torso_rotation_fit']['held_out_arm_error_deg'],axis=0).tolist(),focal_error_percent=float(np.median(r['focal_relative_error_percent'])),mask_iou=float(np.mean(r['mask_iou'])))))


if __name__=='__main__':
    main()
