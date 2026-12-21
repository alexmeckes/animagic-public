"""Local, diagnostic-only hand tracking and length-constrained far-arm inference.

No mesh fitting: a coarse hand region is not an exact material point or joint.
The shoulder/body and elbow pole come from the rejected single-view baseline.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from experiments.salvage_goofy_fall import CHAR, dump, sha
from experiments.salvage_fall_anatomical import VIEWS, bounds, fg, read_frames
from experiments.salvage_fall_anatomical_bank import OUT as SEEDS

OUT=Path('experiments/out/salvage_fall_arm_chain')
ANGLES=[60,120,180,240]
MOTION=CHAR/'concepts/the-stocky-deckhand-takes-a-casual-step-forward--side_high--tex--one-shot/ik/motion.npz'
LIMITS=dict(tracker_visibility=.5,lk_cycle_px=5.,lk_agreement_px=14.4,
            reprojection_px=28.8,heldout_px=43.2,reach_change_diag=.04,min_ray_angle_deg=20.)


def video_path(i):return VIEWS/'outputs'/f'000000_v{i+1:03d}.mp4'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs=[SEEDS/'report.json',SEEDS/'protocol.json',VIEWS/'protocol.json',VIEWS/'cameras.json',MOTION,CHAR/'rig/rig_data.npz']
    inputs += [video_path(i) for i in range(4)]
    inputs += [VIEWS/'rest_views'/f'v{a}.png' for a in ANGLES]
    tracker=Path('animagic/remote/runpod_track.py')
    checkpoint=Path.home()/'.cache/torch/hub/checkpoints/scaled_offline.pth'
    protocol=dict(hypothesis='Additional-view hand tracks and fixed limb lengths provide a coherent far-arm candidate across the fall.',
                  authorization='User requested the local tracking/connected-chain preview despite the prior first-frame chain gate. Diagnostic exception only; prior rejection retained.',
                  workflow='Novel-motion video reconstruction, local diagnostic before remote reconstruction.',
                  rig='Reused conditioned SkinTokens rig and fixed weights; rig remains unqualified.',
                  services='Local CoTracker3 on MPS, OpenCV and SciPy CPU. No remote GPU, fal, SkinTokens, R-DMesh or new views.',
                  budget='Four forward CoTracker calls, one per saved generated view, max 300 seconds each; one fixed camera/chain hypothesis. No threshold sweep.',
                  camera='Requested orbit cameras, fixed first-frame silhouette bbox scale/translation. No joint-dependent camera fit or camera drift.',
                  observation='One coarse far-hand region per view; no guarantee of common surface point or joint center. No rejected shoulder seeds used as observations.',
                  chain='Fixed baseline shoulder, exact rig shoulder-elbow and elbow-wrist lengths; wrist-to-hand region extension assumed collinear with forearm. Elbow pole inferred from baseline; alternatives shown.',
                  baseline='Rejected single-view fall. Torso, shoulder, unmodified bones and elbow pole remain inferred, not truth.',
                  limits=LIMITS,input_hashes={str(p):sha(p) for p in inputs},
                  script_sha256=sha(Path(__file__)),tracker_sha256=sha(tracker),checkpoint_sha256=sha(checkpoint))
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol,'Changed protocol requires a new output directory'
    else:dump(p,protocol)
    return protocol


def track():
    prepare(); reports=json.loads((SEEDS/'report.json').read_text())
    repo=Path.home()/'.cache/torch/hub/facebookresearch_co-tracker_main'
    checkpoint=Path.home()/'.cache/torch/hub/checkpoints/scaled_offline.pth'
    assert (repo/'cotracker/predictor.py').exists() and checkpoint.exists()
    for i,a in enumerate(ANGLES):
        dest=OUT/f'v{a}';dest.mkdir(exist_ok=True)
        row=next(r for r in reports[f'v{a}']['rows'] if r['name']=='R_hand')
        assert row['status']=='proposal'
        q=dest/'queries.npy';np.save(q,np.array([row['pixel']],np.float32))
        tr=dest/'tracks.npz'
        if tr.exists():
            receipt=json.loads((dest/'tracking.json').read_text());assert receipt['sha256']==sha(tr)
            print(a,'reusing saved tracks',flush=True);continue
        env=dict(os.environ,COTRACKER_CKPT=str(checkpoint),PYTORCH_ENABLE_MPS_FALLBACK='1')
        env['PYTHONPATH']=str(repo)+os.pathsep+env.get('PYTHONPATH','')
        cmd=[sys.executable,'animagic/remote/runpod_track.py','--video',str(video_path(i)),
             '--queries',str(q),'--out',str(tr),'--max-width','576','--device','mps']
        started=time.monotonic();print(a,'tracking',flush=True)
        with (dest/'tracking.log').open('w') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        z=np.load(tr);assert z['tracks'].shape==(41,1,2)
        dump(dest/'tracking.json',dict(sha256=sha(tr),elapsed_s=time.monotonic()-started,
                                      video_sha256=sha(video_path(i)),query_sha256=sha(q),
                                      visibility_mean=float(z['visibility'].mean())))
        print(a,'saved',round(time.monotonic()-started,1),'seconds',flush=True)


def cameras():
    data=json.loads((VIEWS/'cameras.json').read_text())['cameras']; result=[]; records={}
    for i,a in enumerate(ANGLES):
        cam=PinholeCamera.from_blender(data[f'v{a}'])
        ref=cv2.imread(str(VIEWS/'rest_views'/f'v{a}.png'));target=read_frames(video_path(i))[0]
        rlo,rhi=bounds(ref);tlo,thi=bounds(target)
        scale=float((thi[1]-tlo[1])/(rhi[1]-rlo[1]));shift=(tlo+thi)/2-scale*(rlo+rhi)/2
        aligned=cam.cropped(scale,-shift[0],-shift[1],576,576)
        result.append(aligned);records[f'v{a}']=dict(camera=aligned.as_dict(),scale=scale,shift=shift.tolist())
    dump(OUT/'cameras.json',records);return result


def ray(cam,pixel):
    direction=np.array([(pixel[0]-cam.cx)/cam.f_px,-(pixel[1]-cam.cy)/cam.f_px,-1.])
    direction=cam.R_wc.T@direction;direction/=np.linalg.norm(direction)
    return -cam.R_wc.T@cam.t_wc,direction


def triangulate(cams,pixels):
    origins,directions=zip(*(ray(c,p) for c,p in zip(cams,pixels)))
    matrices=[np.eye(3)-np.outer(d,d) for d in directions]
    x=np.linalg.lstsq(sum(matrices),sum(m@o for m,o in zip(matrices,origins)),rcond=None)[0]
    def residual(v):return np.concatenate([c.project(v[None])[0]-p for c,p in zip(cams,pixels)])
    fit=least_squares(residual,x,loss='huber',f_scale=14.4,max_nfev=60)
    return fit.x


def chain(shoulder,hand,pole,l1,l2):
    delta=hand-shoulder;distance=np.linalg.norm(delta)
    axis=delta/max(distance,1e-12)
    if distance<1e-12:axis=np.array([1.,0,0])
    reach=np.clip(distance,abs(l1-l2)+1e-6,l1+l2-1e-6)
    end=shoulder+axis*reach
    along=(l1*l1-l2*l2+reach*reach)/(2*reach)
    radius=np.sqrt(max(0.,l1*l1-along*along));center=shoulder+along*axis
    direction=pole-center;direction-=np.dot(direction,axis)*axis
    if np.linalg.norm(direction)<1e-9:
        direction=np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
    direction/=np.linalg.norm(direction);perp=np.cross(axis,direction)
    ring=np.array([center+radius*(np.cos(a)*direction+np.sin(a)*perp) for a in np.linspace(0,2*np.pi,16,endpoint=False)])
    return center+radius*direction,end,ring,float(abs(distance-reach))


def audit_track(frames,points,visibility):
    T=len(frames);cycle=np.full(T,np.nan);agreement=np.full(T,np.nan);okay=np.zeros(T,bool)
    foreground=np.zeros(T,bool);lk_ok=np.zeros(T,bool)
    gray=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
    for t,p in enumerate(points):
        ip=np.rint(p).astype(int)
        if 0<=ip[0]<576 and 0<=ip[1]<576:foreground[t]=fg(frames[t])[ip[1],ip[0]]
        if t==0:cycle[t]=agreement[t]=0;lk_ok[t]=True
        else:
            q=points[t-1].astype(np.float32).reshape(1,1,2)
            fw,s1,_=cv2.calcOpticalFlowPyrLK(gray[t-1],gray[t],q,None,winSize=(31,31),maxLevel=3)
            if fw is not None:
                back,s2,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[t-1],fw,None,winSize=(31,31),maxLevel=3)
                if back is not None:
                    cycle[t]=np.linalg.norm(back[0,0]-q[0,0]);agreement[t]=np.linalg.norm(fw[0,0]-p)
                    lk_ok[t]=bool(s1[0,0] and s2[0,0])
        okay[t]=(visibility[t]>=LIMITS['tracker_visibility'] and foreground[t] and lk_ok[t]
                 and cycle[t]<=LIMITS['lk_cycle_px'] and agreement[t]<=LIMITS['lk_agreement_px'])
    return dict(mask=okay,foreground=foreground,lk_status=lk_ok,cycle_px=cycle,agreement_px=agreement)


def solve():
    prepare();cams=cameras();rig=load_rig(CHAR/'rig/rig_data.npz')
    source=json.loads((VIEWS/'protocol.json').read_text());indices=np.array(source['source_indices']);times=np.array(source['source_times'])
    motion=np.load(MOTION);R=motion['R'][indices];translations=motion['t'][indices]
    assert np.allclose(rig.arm_world,np.eye(4)), 'This diagnostic requires world=armature coordinates'
    joints=rig.heads[None]+translations
    s,e,w=[rig.bone_names.index(n) for n in ['R_Upperarm','R_Forearm','R_Hand']]
    hand_region=np.average(rig.verts_arm,axis=0,weights=rig.weights[:,w]**4)
    hand_base=np.einsum('tij,j->ti',R[:,w],hand_region-rig.heads[w])+joints[:,w]
    l1=float(np.linalg.norm(rig.heads[e]-rig.heads[s]));lf=float(np.linalg.norm(rig.heads[w]-rig.heads[e]))
    extension=float(np.linalg.norm(hand_region-rig.heads[w]));l2=lf+extension
    tracks=[];masks=[];audits=[]
    for i,a in enumerate(ANGLES):
        z=np.load(OUT/f'v{a}'/'tracks.npz');p=z['tracks'][:,0];vis=z['visibility'][:,0]
        audit=audit_track(read_frames(video_path(i)),p,vis)
        np.savez_compressed(OUT/f'v{a}'/'track_audit.npz',**audit,visibility=vis)
        tracks.append(p);masks.append(audit['mask']);audits.append(audit)
    tracks=np.stack(tracks);masks=np.stack(masks);T=len(indices)
    raw=np.full((T,3),np.nan);estimated=hand_base.copy();elbows=joints[:,e].copy();wrists=joints[:,w].copy()
    rings=np.full((T,16,3),np.nan);errors=np.full((4,T),np.nan);heldout=np.full((4,T),np.nan)
    trusted=np.zeros(T,bool);reach_changes=np.full(T,np.nan);ray_angles=np.full(T,np.nan)
    details=[]
    for t in range(T):
        ids=np.flatnonzero(masks[:,t]);reason=[]
        if len(ids)>=2:
            selected=[cams[i] for i in ids];pixels=tracks[ids,t]
            raw[t]=triangulate(selected,pixels)
            for i in range(4):errors[i,t]=np.linalg.norm(cams[i].project(raw[t,None])[0]-tracks[i,t])
            if len(ids)>=3:
                for i in ids:
                    remaining=[j for j in ids if j!=i]
                    x=triangulate([cams[j] for j in remaining],tracks[remaining,t])
                    heldout[i,t]=np.linalg.norm(cams[i].project(x[None])[0]-tracks[i,t])
            rays=[ray(cams[i],tracks[i,t])[1] for i in ids]
            ray_angles[t]=max(np.degrees(np.arccos(np.clip(abs(np.dot(u,v)),-1,1))) for k,u in enumerate(rays) for v in rays[k+1:])
            elbows[t],estimated[t],rings[t],reach_changes[t]=chain(joints[t,s],raw[t],joints[t,e],l1,l2)
            wrists[t]=elbows[t]+lf/l2*(estimated[t]-elbows[t])
            if np.max(errors[ids,t])>LIMITS['reprojection_px']:reason.append('view_disagreement')
            if len(ids)<3:reason.append('no_heldout_view')
            elif np.nanmax(heldout[ids,t])>LIMITS['heldout_px']:reason.append('heldout_disagreement')
            if reach_changes[t]>LIMITS['reach_change_diag']*rig.diag:reason.append('outside_fixed_shoulder_reach')
            if ray_angles[t]<LIMITS['min_ray_angle_deg']:reason.append('poor_ray_geometry')
            if any(cams[i].to_camera(raw[t,None])[0,2]>=0 for i in ids):reason.append('behind_camera')
            trusted[t]=not reason
        else:reason.append('fewer_than_two_locally_valid_views')
        details.append(dict(frame=int(indices[t]),time=float(times[t]),local_views=[ANGLES[i] for i in ids],
                            passes_numeric_diagnostic=bool(trusted[t]),reasons=reason))
    # Known-projection controls validate geometry, not generated correspondence.
    control_points=hand_base[::5]
    recovery=[np.linalg.norm(triangulate(cams,np.stack([c.project(p[None])[0] for c in cams]))-p) for p in control_points]
    chain_control=[]
    for t in np.flatnonzero(np.isfinite(raw[:,0])):
        chain_control.append(max(abs(np.linalg.norm(elbows[t]-joints[t,s])-l1),abs(np.linalg.norm(wrists[t]-elbows[t])-lf),abs(np.linalg.norm(estimated[t]-wrists[t])-extension)))
    assert max(recovery)<1e-6*rig.diag and max(chain_control,default=0)<1e-6*rig.diag
    np.savez_compressed(OUT/'candidate.npz',joints=joints,hand_baseline=hand_base,hand_raw=raw,hand=estimated,
                        elbow=elbows,wrist=wrists,elbow_alternatives=rings,tracks=tracks,observation_mask=masks,
                        passes_numeric=trusted,reprojection_px=errors,heldout_px=heldout,reach_change=reach_changes,
                        source_indices=indices,source_times=times,shoulder_id=s,elbow_id=e,wrist_id=w)
    def stats(v):
        v=v[np.isfinite(v)]
        return dict(count=len(v),median=float(np.median(v)) if len(v) else None,p95=float(np.percentile(v,95)) if len(v) else None,max=float(v.max()) if len(v) else None)
    report=dict(status='diagnostic_only_needs_visual_review',frames=T,numeric_pass_frames=int(trusted.sum()),
                local_valid_frames={str(a):int(masks[i].sum()) for i,a in enumerate(ANGLES)},
                reprojection_px=stats(errors[masks]),heldout_px=stats(heldout),reach_change_diag=stats(reach_changes/rig.diag),
                controls=dict(exact_projection_max_error=float(max(recovery)),chain_max_length_error=float(max(chain_control,default=0))),
                lengths=dict(upperarm=l1,forearm=lf,hand_extension=extension),frames_report=details,
                limits='Numeric pass is not anatomical or visual acceptance. Fixed shoulders/pole from rejected baseline; hand regions may be different surface points. Elbow ring is ambiguity, not measured motion.')
    dump(OUT/'report.json',report);print(json.dumps({k:v for k,v in report.items() if k!='frames_report'},indent=2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['track','solve']);args=ap.parse_args()
    (track if args.stage=='track' else solve)()
