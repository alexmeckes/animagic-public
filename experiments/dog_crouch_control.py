"""Known-pose recovery on the calibrated SkinTokens rig, without AI-video noise.

The exact marker control tests the existing fitter, not an image detector. All
synthetic labels are provided, including occluded ones; that is an oracle input.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from calibrate_dog_skintokens import fk, skin, measure

OUT=ROOT/'experiments/out/dog_crouch_control'
CAL=ROOT/'experiments/out/dog_skintokens_calibration'
BASE=CAL/'hop/orientation'
SOURCE=ROOT/'experiments/fit_turn_hop_structure.py'
CHAINS={'front_left':[13,14,15], 'front_right':[3,4,5],
        'hind_left':[21,22,23,24], 'hind_right':[26,27,28,29]}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')


def prepare():
    OUT.mkdir(exist_ok=False)
    r=load_rig(CAL/'rig_data.npz')
    protocol=dict(path='Known-pose control supporting novel-motion video reconstruction on the original SkinTokens rig.',
        hypothesis='The shared front-elbow/rear-knee box in the hop fitter excludes the inward elbow flexion required by a planted crouch on this rig.',
        fixed='Same calibrated weights, bones, mesh, exact camera, nine marker definitions, objective, initialization and optimizer budgets.',
        variants=['original_bounds','front_elbow_bounds'],
        change='Only front elbow X limits: [-10,140] to [-110,20] degrees; other bounds unchanged. Historical front-leg test used this sign convention. This is a case-specific prior, not a veterinary range.',
        truth='Five poses: neutral, .02m lower, .045m lower, .025m lower, neutral. Sagittal leg IK holds four foot joint pivots and global sole-axis directions at rest. Actual skin contact measured separately.',
        observations='Exact camera-projected nine markers AND exact body-relative nine-marker 3D evidence; oracle control, not image detection, occlusion handling or real video.',
        budgets='Original120 body +320 joint iterations, followed by original320 orientation correction. One run per box, no sweep.',
        gates=dict(joint_rms_over_height_max=.01,skin_p95_over_height_max=.015,source_p95_pixels_max=2.,
                   paw_axis_rotation_max_degrees=10.,neutral_skin_error_max=1e-5),
        hashes={str(p.relative_to(ROOT)):sha(p) for p in [SOURCE,CAL/'rig_data.npz',BASE/'camera.json',BASE/'registration.json',Path(__file__)]},
        limitations='Authored diagnostic poses, not recovered hop or fully qualified canine motion/contact. The two bounds may still leave limb depth/twist ambiguous.')
    save(OUT/'protocol.json',protocol)
    angles=np.zeros((5,31,3));root=np.zeros((5,3));depths=[0,.02,.045,.025,0]
    author=[]
    for i,drop in enumerate(depths):
        root[i,2]=-drop
        if not drop:continue
        for name,chain in CHAINS.items():
            front=name.startswith('front')
            seed=np.array([30,-60,30] if front else [-25,65,-55,15])*drop/.045
            lo=np.array([-75,-110,-55] if front else [-110,-10,-115,-50])
            hi=np.array([75,20,55] if front else [75,140,40,50])
            def residual(x):
                q=np.zeros((1,31,3));q[0,chain,0]=x
                rr,pp=fk(r,q);point=pp[0,chain[-1]]+root[i]
                geom=(point-r.heads[chain[-1]])[1:]/.1
                sole=np.array([np.deg2rad(x.sum())])
                # Hind chain has one redundant angle; weak seed preference only
                # selects the authored pose and never enters recovery.
                return np.r_[geom,sole, .0001*(x-seed)/90] if not front else np.r_[geom,sole]
            sol=least_squares(residual,seed,bounds=(lo,hi),max_nfev=150,gtol=1e-12,xtol=1e-12,ftol=1e-12)
            angles[i,chain,0]=sol.x
            author.append(dict(frame=i,chain=name,degrees=sol.x.tolist(),residual=residual(sol.x).tolist(),success=bool(sol.success)))
    rot,pos=fk(r,angles);pos+=root[:,None]
    vertices=skin(r,r.weights,rot,pos)
    np.savez_compressed(OUT/'truth.npz',angles=np.deg2rad(angles),root=root,R=rot,position=pos,vertices=vertices,fps=6)
    save(OUT/'authoring.json',author)
    # Reuse precisely the current fitter's skin-marker regions.
    masks=dict(np.load(BASE/'marker-regions.npz'));ann=read(BASE/'annotations.json');names=ann['names']
    markers=[]
    for i,name in enumerate(names):
        markers.append(pos[:,[0,2,8][i]] if i<3 else vertices[:,masks[name]].mean(1))
    markers=np.stack(markers,axis=1)
    reg=read(BASE/'registration.json');scale=reg['scale'];off=np.array(reg['offset'])
    recovery=markers*scale+off
    camera=read(BASE/'camera.json');matrix=np.array(camera['matrix'])
    uv=recovery@matrix.T*camera['scale']+camera['shift']
    ann['method']='Exact synthetic marker projection, all labels supplied including hidden points. Not AI footage or automatic detection.'
    ann['ambiguities']=['Perfect oracle evidence for a solver control; no test of real image annotations or depth recovery.']
    ann['calibration']['source_xy']={n:uv[0,names.index(n)].tolist() for n in ann['calibration']['source_xy']}
    ann['frames']=[dict(frame=i,shape_body_yaw=0.,landmarks=[dict(name=n,source_xy=uv[i,j].tolist(),
        source_weight=1.,shape_xyz=recovery[i,j].tolist(),shape_weight=1.,source_evidence='Exact synthetic projection',
        shape_evidence='Exact oracle 3D marker; privileged input for isolation') for j,n in enumerate(names)]) for i in range(5)]
    orientation=read(BASE/'orientation-evidence.json')
    forward=-rot[:,[15,5,24,29]][:,:,:,1];directions=forward@matrix.T
    directions/=np.maximum(np.linalg.norm(directions,axis=-1,keepdims=True),1e-12)
    orientation.update(toe_image_directions=directions.tolist(),toe_valid=np.ones((5,4)).tolist(),
        reason='Exact projected axes from known synthetic pose. Same orientation objective and pose indices as original fitter.')
    save(OUT/'annotations.json',ann);save(OUT/'orientation-evidence.json',orientation)
    save(OUT/'truth-deformation.json',measure(r,vertices))
    bounds=read(BASE/'fit-protocol.json')['joint_bounds_degrees'];lo=np.array(bounds['lower']);hi=np.array(bounds['upper'])
    violations=np.argwhere((angles<lo-1e-6)|(angles>hi+1e-6))
    save(OUT/'bounds-audit.json',dict(violations=[dict(pose=int(f),bone=r.bone_names[j],axis=int(a),
         truth=float(angles[f,j,a]),lower=float(lo[j,a]),upper=float(hi[j,a])) for f,j,a in violations],
         interpretation='Only front elbows should violate the original box; other known-pose components fit its bounds.'))
    assert all(j in [4,14] and a==0 for f,j,a in violations) and len(violations)>0
    for variant in protocol['variants']:
        p=OUT/variant;p.mkdir();(p/'orientation').mkdir()
        for folder in [p,p/'orientation']:
            (folder/'rig_data.npz').symlink_to(CAL/'rig_data.npz')
            for name in ['annotations.json','orientation-evidence.json']:shutil.copyfile(OUT/name,folder/name)
            for name in ['rest.npz','registration.json']:shutil.copyfile(BASE/name,folder/name)
        write_fitter(p,variant=='front_elbow_bounds')
    print(json.dumps(read(OUT/'bounds-audit.json'),indent=2))


def write_fitter(p,corrected):
    code=SOURCE.read_text()
    code=code.replace('R=Path(__file__).resolve().parents[1]',f'R=Path({str(ROOT)!r})')
    code=code.replace("P=R/'experiments/out/dog_turn_hop_structure'",f'P=Path({str(p)!r})')
    line=next(x for x in code.splitlines() if x.startswith(' cal=least_squares('))
    c=read(BASE/'camera.json');params=[c['azimuth'],c['elevation'],float(np.log(c['scale'])),*c['shift']]
    code=code.replace(line,f' from types import SimpleNamespace\n cal=SimpleNamespace(x=np.array({params!r}),success=True) # exact fixed control camera')
    if corrected:
        old='bound([4,14,22,27],[-10,-10,-10],[140,10,10])'
        assert code.count(old)==1
        code=code.replace(old,'bound([22,27],[-10,-10,-10],[140,10,10]);bound([4,14],[-110,-10,-10],[20,10,10])')
    code=code.replace("source_landmarks='Agent annotated; not a fully automatic detection benchmark'", "source_landmarks='Exact synthetic oracle evidence; not image detection or AI video'")
    (p/'executed-fit.py').write_text(code)


def fit():
    protocol=read(OUT/'protocol.json')
    assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
    for variant in protocol['variants']:
        p=OUT/variant
        for args,folder in [([],p),(['--orientation'],p/'orientation')]:
            if (folder/'motion.npz').exists():
                # Resume only unfinished stages; do not rerun a completed fit.
                fp=read(folder/'fit-protocol.json')
                assert sha(folder/'annotations.json')==fp['frozen']['annotations']
                assert sha(folder/'rig_data.npz')==fp['frozen']['rig']
                continue
            with (folder/'fit.log').open('w') as log:
                subprocess.run([sys.executable,str(p/'executed-fit.py'),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
    evaluate()


def evaluate():
    r=load_rig(CAL/'rig_data.npz');truth=np.load(OUT/'truth.npz');H=np.ptp(r.verts_arm[:,2]);result={}
    for variant in ['original_bounds','front_elbow_bounds']:
        for suffix in ['', '/orientation']:
            p=OUT/(variant+suffix);m=np.load(p/'motion.npz');v=np.load(p/'evaluated.npz')['vertices']
            err=np.linalg.norm(v-truth['vertices'],axis=-1)/H
            joint=np.linalg.norm(m['position']-truth['position'],axis=-1)/H
            relative=m['R'][:,[15,5,24,29]]@truth['R'][:,[15,5,24,29]].swapaxes(-1,-2)
            angle=np.rad2deg(np.arccos(np.clip((np.trace(relative,axis1=-2,axis2=-1)-1)/2,-1,1)))
            metric=dict(skin_p95_over_height=float(np.percentile(err,95)),skin_max_over_height=float(err.max()),
                joint_rms_over_height=float(np.sqrt((joint**2).mean())),joint_max_over_height=float(joint.max()),
                per_pose_joint_rms_over_height=np.sqrt((joint**2).mean(1)).tolist(),
                paw_rotation_max_degrees=float(angle.max()),source_p95_pixels=read(p/'fit-metrics.json')['source_visible_p95_pixels'],
                recovered_elbow_degrees=np.rad2deg(m['angles'][:,[14,4],0]).tolist(),
                truth_elbow_degrees=np.rad2deg(truth['angles'][:,[14,4],0]).tolist())
            gates=read(OUT/'protocol.json')['gates']
            metric['gates']=dict(joints=metric['joint_rms_over_height']<=gates['joint_rms_over_height_max'],
                 skin=metric['skin_p95_over_height']<=gates['skin_p95_over_height_max'],
                 pixels=metric['source_p95_pixels']<=gates['source_p95_pixels_max'],
                 paw_orientation=metric['paw_rotation_max_degrees']<=gates['paw_axis_rotation_max_degrees'])
            metric['passed']=all(metric['gates'].values());result[variant+suffix]=metric
    save(OUT/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','fit','evaluate']);args=parser.parse_args()
    {'prepare':prepare,'fit':fit,'evaluate':evaluate}[args.stage]()
