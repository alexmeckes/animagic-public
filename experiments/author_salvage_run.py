"""Authored Salvage run: explicit foot poses and two-bone IK, no recovered motion.

Blender Z up / -Y forward. Original rest geometry and 45-bone hierarchy are
retained. Primary chains drive the skin; helpers inherit their parent motion.
"""
from pathlib import Path
from dataclasses import replace
import json
import subprocess

import numpy as np
import torch
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.spatial.transform import Rotation

from animagic import bvh, vcache
from animagic.arm_pose import shoulder_frame, bend_frame
from animagic.rig import load_rig
from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.stages.fit import build_bvh
from animagic.stages.cleanup import motion_vertices
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export
from experiments.repair_salvage_skin import repair, smoothstep, strain_report
from experiments.evaluate_skintokens_seams import patch_skin, compare_surface

CHAR=Path('runs/salvage-pear')
OUT=Path('experiments/out/salvage_authored_run')
FPS=60
PERIOD=.8


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def rotate_x(deg):
    return Rotation.from_euler('x',deg,degrees=True).as_matrix()


def segment_frame(direction):
    z=direction/np.linalg.norm(direction)
    x=np.array([1.,0.,0.]);x-=z*(x@z);x/=np.linalg.norm(x)
    return np.stack([x,np.cross(z,x),z],axis=1)


def two_bone(hip,ankle,a,b):
    offset=ankle-hip;length=np.linalg.norm(offset)
    if not abs(a-b)+1e-5 < length < a+b-1e-5:
        raise ValueError(f'Authored target outside leg reach: {length:.5f} vs {a+b:.5f}')
    direction=offset/length
    bend=np.array([0.,-1.,0.]);bend-=direction*(bend@direction);bend/=np.linalg.norm(bend)
    along=(a*a-b*b+length*length)/(2*length)
    knee=hip+direction*along+bend*np.sqrt(max(a*a-along*along,0))
    return knee


def foot_pose(phase):
    """Straight stance travel; authored heel lift and forward recovery in swing."""
    stance=.32
    if phase<=stance:
        y=-.075+.15*phase/stance
        z=0.
        pitch=10*smoothstep(.23,stance,phase)
    else:
        keys=np.array([stance,.44,.58,.76,.9,1.])
        y=float(CubicHermiteSpline(keys,[.075,.11,.04,-.065,-.10,-.075],[.15/stance,0,-.55,-.45,0,.15/stance])(phase))
        z=float(CubicHermiteSpline(keys,[0,.025,.035,.025,.006,0],[0,.15,0,-.13,-.1,0])(phase))
        pitch=float(CubicSpline(keys,[10,16,8,-3,-2,0],bc_type=((1,0),(1,0)))(phase))
    return y,z,pitch


def authored_pose(rig,phase,mode='run'):
    names={n:i for i,n in enumerate(rig.bone_names)}
    B=rig.n_bones;D=np.zeros((B,3,3));P=np.zeros((B,3))
    if mode=='run':
        # Compression follows contact, then the hips rise into the flight pose.
        key=np.array([0,.10,.25,.36,.5,.60,.75,.86,1.])
        height=float(CubicSpline(key,[.323,.312,.328,.339,.323,.312,.328,.339,.323],bc_type='periodic')(phase))
        hip=np.array([.004*np.sin(2*np.pi*phase),.007,height])
        pelvis=Rotation.from_euler('xyz',[5,1.5*np.sin(2*np.pi*phase),2*np.sin(2*np.pi*phase)],degrees=True).as_matrix()
    else:
        hip=np.array([0.,.007,.32 if mode=='crouch' else .345])
        pelvis=rotate_x(0)
    D[0]=np.eye(3);P[0]=rig.heads[0]+hip-rig.heads[names['Hip']]
    overrides={names['Hip']:pelvis}
    knees={};ankles={};foot_rot={}
    # Determine hips with the authored pelvis before solving the leg chains.
    for side,sign in [('L',1),('R',-1)]:
        thigh,calf,foot=[names[side+'_'+n] for n in ['Thigh','Calf','Foot']]
        h=hip+pelvis@(rig.heads[thigh]-rig.heads[names['Hip']])
        p=(phase+(0 if side=='L' else .5))%1
        y,z,pitch=foot_pose(p) if mode=='run' else (0.,.045 if mode=='raised_knee' and side=='L' else 0.,0.)
        if mode=='raised_knee' and side=='L':y=-.08
        rotation=rotate_x(pitch)
        ids=np.flatnonzero((rig.weights[:,foot]>.99)&(rig.verts_world[:,2]<.07))
        if len(ids)<8:raise ValueError('Boot must have a rigid sole region')
        relative=(rig.verts_arm[ids]-rig.heads[foot])@rotation.T
        # Contact pose uses the actual boot geometry; heel lift pivots about its
        # lowest sole point. Swing height is explicit, not an inferred contact.
        ankle=np.array([sign*.108,y,float(-relative[:,2].min()+z+.0003)])
        knee=two_bone(h,ankle,np.linalg.norm(rig.heads[calf]-rig.heads[thigh]),np.linalg.norm(rig.heads[foot]-rig.heads[calf]))
        overrides[thigh]=segment_frame(knee-h)@segment_frame(rig.heads[calf]-rig.heads[thigh]).T
        overrides[calf]=segment_frame(ankle-knee)@segment_frame(rig.heads[foot]-rig.heads[calf]).T
        overrides[foot]=rotation
        knees[side]=knee;ankles[side]=ankle;foot_rot[side]=rotation
    # Body lean and opposing chest rotation are deliberate, small authored arcs.
    torso=pelvis@rotate_x(6 if mode=='run' else 0)
    overrides[names['Spine01']]=torso
    overrides[names['Spine02']]=torso
    overrides[names['Head']]=rotate_x(2 if mode=='run' else 0)
    for side,sign in [('L',1),('R',-1)]:
        u,e,h=[names[side+'_'+n] for n in ['Upperarm','ForearmRepair','HandRepair']]
        swing=np.deg2rad(sign*26*np.cos(2*np.pi*phase)) if mode=='run' else 0.
        abd=np.deg2rad(34);bend=np.deg2rad(82+sign*5*np.sin(2*np.pi*phase) if mode=='run' else 75)
        direction=torch.tensor([sign*np.sin(abd),np.cos(abd)*np.sin(swing),-np.cos(abd)*np.cos(swing)])
        frame=shoulder_frame(direction)
        rest_upper=shoulder_frame(torch.tensor(rig.heads[e]-rig.heads[u]))
        rest_fore=shoulder_frame(torch.tensor(rig.heads[h]-rig.heads[e]))
        overrides[u]=torso@(frame@rest_upper.T).numpy()
        overrides[e]=torso@(bend_frame(frame[None],torch.tensor([bend]))[0]@rest_fore.T).numpy()
    for b,parent in enumerate(rig.parents):
        if parent<0:continue
        D[b]=overrides.get(b,D[parent])
        P[b]=P[parent]+D[parent]@(rig.heads[b]-rig.heads[parent])
    for side in 'LR':
        error=np.linalg.norm(P[names[side+'_Foot']]-ankles[side])
        if error>1e-6:raise ValueError(f'IK/FK mismatch {side}: {error}')
    return D,P-rig.heads,{'phase':float(phase),'mode':mode,'hip':hip.tolist(),
        'ankles':{s:v.tolist() for s,v in ankles.items()},'knees':{s:v.tolist() for s,v in knees.items()}}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'rig_adjustment.log').open('w') as log:
        subprocess.run([str(Settings().blender_bin),'-b','--factory-startup','--python','experiments/blender_salvage_author_rig.py',
            '--','--input',str(CHAR/'rig/rigged.glb'),'--out',str(OUT/'rig_base.glb')],stdout=log,stderr=subprocess.STDOUT,check=True)
    run_script(Settings(),'export_rig_data',input=str(OUT/'rig_base.glb'),out=str(OUT/'rig_base.npz'),log_path=OUT/'base_extract.log')
    original=load_rig(OUT/'rig_base.npz')
    weights,info=repair(original)
    # Rigid lower boots, smooth ankle transition. No weights trained on recovered motion.
    z=original.verts_world[:,2]
    for side,mask in [('L',original.verts_world[:,0]>=0),('R',original.verts_world[:,0]<0)]:
        foot=original.bone_names.index(side+'_Foot')
        amount=(1-smoothstep(.065,.105,z))*mask
        weights*=1-amount[:,None];weights[:,foot]+=amount
    top=np.argsort(-weights,axis=1)[:,:4];limited=np.zeros_like(weights)
    np.put_along_axis(limited,top,np.take_along_axis(weights,top,axis=1),axis=1);weights=limited/limited.sum(1,keepdims=True)
    with np.load(OUT/'rig_base.npz') as src:data=dict(src)
    np.savez_compressed(OUT/'weights.npz',**{**data,'weights':weights.astype(np.float32)})
    patch_skin(OUT/'rig_base.glb',OUT/'rigged.glb',original,weights)
    run_script(Settings(),'export_rig_data',input=str(OUT/'rigged.glb'),out=str(OUT/'rig_data.npz'),log_path=OUT/'extract.log')
    rig=load_rig(OUT/'rig_data.npz')
    profiles=[authored_pose(rig,0,mode) for mode in ['standing','crouch','raised_knee']]
    n=round(FPS*PERIOD);poses=[authored_pose(rig,i/n) for i in range(n)]
    R=np.array([p[0] for p in poses]);t=np.array([p[1] for p in poses]);v=motion_vertices(rig,R,t)
    dump(OUT/'pose_controls.json',{'fps':FPS,'period':PERIOD,'stance_fraction':.32,
        'front':[0,-1,0],'source':'Explicit authored phase poses, no video/tracking solve',
        'named_pose_checks':[p[2] for p in profiles],'run':[p[2] for p in poses]})
    pr=np.array([p[0] for p in profiles]);pt=np.array([p[1] for p in profiles])
    np.savez_compressed(OUT/'pose_checks.npz',R=pr,t=pt)
    dump(OUT/'skin_pose_checks.json',{'skin':info,'rest_payload':compare_surface(CHAR/'rig/rigged.glb',OUT/'rigged.glb'),
        'named_poses':strain_report(original,motion_vertices(rig,pr,pt)),
        'run':strain_report(original,v)})
    np.savez_compressed(OUT/'solve.npz',R=R,t=t,fps=FPS)
    bvh.write(build_bvh(rig,np.r_[R,R[:1]],np.r_[t,t[:1]],FPS),OUT/'run.bvh')
    export=export_skeletal(Settings(),OUT/'rigged.glb',OUT/'run.bvh',OUT,preview=False,loop=True,bake_npz=OUT/'bake.npz',log_dir=OUT)
    quality=check_export(Settings(),OUT/'rig_data.npz',{'glb':export['out']},OUT/'quality',frames=n+1,fps=FPS,
        playback='loop',expected=OUT/'bake.npz',first_frame=0)
    dump(OUT/'result.json',{'status':quality['status'],'quality':str(quality['report']),'export':str(export['out']),
        'duration_seconds':PERIOD,'frames':n,'fps':FPS,'authored':True,'video_motion_used':False,
        'belt_speed_model_units_per_second':.15/(.32*PERIOD),'limitations':['Static-world slip is not appropriate for in-place forward travel.',
        'Three named deformation poses and this run are checks, not universal rig qualification.']})
    print('Authored',OUT,flush=True)


if __name__=='__main__':main()
