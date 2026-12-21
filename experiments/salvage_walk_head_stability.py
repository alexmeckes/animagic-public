"""Source head-axis tilt with neutral unobserved orientation; freeze body and joints."""
import json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from experiments.salvage_goofy_fall import sha,dump
from experiments.salvage_h3_region_fit import components
from experiments.salvage_head_structure import Renderer,canonical

OUT=ROOT/'experiments/out/salvage_walk_head_stability'
PRIOR=ROOT/'experiments/out/salvage_reference_consistency'
WALK=ROOT/'experiments/out/salvage_walk_first'
CHAR=ROOT/'runs/salvage-conditioned-tumble'


def head_axis(rgb):
    _,masks=components(rgb,'head');mask=masks[0];y,x=np.where(mask)
    val,vec=np.linalg.eigh(np.cov(np.stack([x,y],axis=0)));v=vec[:,-1]
    if v[1]>0:v=-v
    return float(np.arctan2(v[0],-v[1])),float(val[1]/val[0]),mask


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    paths=[Path(__file__),PRIOR/'walk-corrected.npz',WALK/'reference.mp4',WALK/'stages.json',CHAR/'rig/rig_data.npz',CHAR/'rig/rigged.glb',CHAR/'rig/turnaround/cameras.json',CHAR/'rig/turnaround/side_high_tracking.png',ROOT/'experiments/salvage_h3_region_fit.py',ROOT/'experiments/salvage_head_structure.py']
    protocol=dict(hypothesis='Head wobble comes from inheriting noisy short-neck direction; replace only global Head orientation with visible source tilt and a neutral prior for unknown axes.',
        budget='One deterministic head-orientation trial, no sweep or new GPU/video generation.',
        evidence='Largest cyan head component PCA axis at every original source frame; source-relative image-plane tilt, not verified 3D facing.',
        prior='Reference global Head orientation for unobserved yaw/pitch. Applies only to this straight walking clip; no automatic route enabling or generalization to turns/nods/falls.',
        filter='Gaussian sigma=2 source frames (24FPS), nearest boundary, no fitted filter sweep. Require component eigenvalue ratio>1.2. Align axis relative to original starting render.',
        change='Head17 global rotation = optical-axis rotation by negative observed image tilt delta. All joint positions and all other global rotations unchanged; Head is a leaf.',
        evaluation='Angular speeds, visible source head shape/placement, actual mesh/neck strain, head acceleration, unchanged hands/feet/body and proper rotations. No claim that less motion alone is correct.',
        hashes={str(p.relative_to(ROOT)):sha(p) for p in paths})
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:dump(p,protocol)
    assert not (OUT/'stabilized.npz').exists(),'Preserve completed candidate'
    cap=cv2.VideoCapture(str(WALK/'reference.mp4'));images=[];angles=[];ratios=[];masks=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);a,r,m=head_axis(rgb);images.append(rgb);angles.append(a);ratios.append(r);masks.append(m)
    cap.release();assert min(ratios)>1.2
    a0,_,_=head_axis(cv2.cvtColor(cv2.imread(str(CHAR/'rig/turnaround/side_high_tracking.png')),cv2.COLOR_BGR2RGB))
    delta=gaussian_filter1d(np.unwrap(angles)-a0,2,mode='nearest')
    stages=json.loads((WALK/'stages.json').read_text());indices=json.loads(Path(stages['inputs']['conditioning']).read_text())['selected_indices']
    cam=json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high'];axis=np.array(cam['matrix_world'])[:3,2]
    base=np.load(PRIOR/'walk-corrected.npz');z={k:base[k].copy() for k in base.files}
    z['R'][:,17]=Rotation.from_rotvec(-delta[indices,None]*axis).as_matrix()
    np.savez_compressed(OUT/'baseline.npz',**dict(base));np.savez_compressed(OUT/'stabilized.npz',**z)
    dump(OUT/'source-axis.json',dict(reference_angle_deg=float(np.degrees(a0)),angles_deg=np.degrees(angles).tolist(),smoothed_delta_deg=np.degrees(delta).tolist(),axis_ratios=ratios,selected_indices=indices))
    rr=Renderer();r=rr.rig;dom=r.weights.argmax(1);edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);rest=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);edges,rest=edges[rest>1e-5],rest[rest>1e-5];head_edges=np.isin(dom[edges],[16,17]).any(1)
    report={};allmesh={}
    for name,motion in [('baseline',base),('stabilized',z)]:
        R,P=motion['R'],motion['position'];fps=float(motion['fps']);verts=np.stack([rr.vertices(a,b) for a,b in zip(R,P)]);allmesh[name]=verts
        rates=np.degrees(Rotation.from_matrix(R[1:,17]@R[:-1,17].swapaxes(-1,-2)).magnitude())*fps
        strain=np.linalg.norm(verts[:,edges[:,0]]-verts[:,edges[:,1]],axis=-1)/rest;rows=[]
        for t,f in enumerate(indices):
            mask=rr.render(verts[t],False)>0;y,x=np.where(mask);sy,sx=np.where(masks[f]);center=np.array([x.min()+x.max(),y.min()+y.max()]);target=np.array([(sx.min()+sx.max())/2,(sy.min()+sy.max())/2]);a=canonical(mask.astype(np.uint8))[0]>0;b=canonical(masks[f])[0]>0
            rows.append(dict(frame=t,source_frame=f,center_error_px=float(np.linalg.norm(center-target)),normalized_head_iou=float((a&b).sum()/max(1,(a|b).sum()))))
        report[name]=dict(head_angular_speed_deg_s_max=float(rates.max()),head_angular_speed_deg_s_mean=float(rates.mean()),head_vertex_acceleration_max=float(np.linalg.norm(np.diff(verts[:,dom==17],n=2,axis=0)*fps**2,axis=-1).max()),
            neck_head_edge_stretch_max=float(strain[:,head_edges].max()),neck_head_edge_stretch_p99=float(np.percentile(strain[:,head_edges],99)),
            head_center_error_px_mean=float(np.mean([x['center_error_px'] for x in rows])),normalized_head_iou_mean=float(np.mean([x['normalized_head_iou'] for x in rows])),frames=rows)
    unchanged=r.weights[:,17]==0
    checks=dict(all_joint_positions_max_error=float(abs(z['position']-base['position']).max()),other_rotations_max_error=float(abs(z['R'][:,:17]-base['R'][:,:17]).max()),
        unaffected_mesh_max_error=float(abs(allmesh['stabilized'][:,unchanged]-allmesh['baseline'][:,unchanged]).max()),
        hands_feet_max_error=float(abs(allmesh['stabilized'][:,np.isin(dom,[3,4,7,8,15,21])]-allmesh['baseline'][:,np.isin(dom,[3,4,7,8,15,21])]).max()))
    assert all(v<1e-12 for v in checks.values())
    dump(OUT/'metrics.json',report);dump(OUT/'preservation.json',checks)
    print(json.dumps({k:{a:b for a,b in v.items() if a!='frames'} for k,v in report.items()},indent=2))


if __name__=='__main__':run()
