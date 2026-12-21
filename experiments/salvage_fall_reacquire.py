"""Phase-wise region re-detection and short tracks, with explicit unknown side.

Feature proposals are coarse anatomical regions, not supervised joint detections.
No reference pose or drifting trajectory restricts the later image search.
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

from animagic.rig import load_rig
import experiments.salvage_fall_anatomical as feature_module
from experiments.salvage_fall_anatomical import Features, anchors, feature_points, fg, read_frames, VIEWS
from experiments.salvage_fall_anatomical_bank import bank_features, OUT as SEEDS
from experiments.salvage_fall_arm_chain import OUT as BASELINE, CHAR, ANGLES, video_path, audit_track
from experiments.salvage_goofy_fall import dump, sha

OUT=Path('experiments/out/salvage_fall_reacquire')
PHASES=[0,6,12,18,24,30,36,40]
PARTS=['hand','elbow','shoulder','hip','knee','foot']
LIMITS=dict(min_cosine=.60,part_margin=.02,nms_px=43.2,max_candidates_per_part=3,
            half_window_frames=6,bridge_px=28.8,bridge_min_samples=3,bridge_margin_px=14.4)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs=[SEEDS/'report.json',BASELINE/'report.json',BASELINE/'candidate.npz',VIEWS/'protocol.json',CHAR/'rig/rig_data.npz']
    inputs += [video_path(i) for i in range(4)]
    inputs += [Path('experiments/salvage_fall_anatomical.py'),Path('experiments/salvage_fall_anatomical_bank.py'),Path('experiments/salvage_fall_arm_chain.py'),Path('animagic/remote/runpod_track.py')]
    inputs += [VIEWS/'rest_views'/f'v{a}{suffix}' for a in [0,*ANGLES] for suffix in ['.png','_projection.npz']]
    protocol=dict(hypothesis='Fresh side-agnostic region detections at eight phases and short overlapping tracks recover hands after frame-zero drift.',
                  workflow='Novel-motion reconstruction; local visibility/reacquisition diagnostic.',
                  character='Same conditioned SkinTokens Salvage rig; unqualified and unchanged.',
                  source='Same saved SV4D fall, 41 samples with original source clock.',
                  detector='Grayscale DINOv2 region-feature bank, rest references plus accepted first-frame proposals. Global foreground search, competing-part margin and NMS; not a supervised pose model.',
                  side='Only original R-hand seed is side-labelled. Later hand detections remain anonymous unless short tracks uniquely bridge to its connected component.',
                  arm='Shoulder/elbow are independent region candidates; not joint centers or connected anatomical chains.',
                  budget='One detector configuration, eight phases in four views, at most 32 local CoTracker calls (300s each). No parameter sweep or remote inference.',
                  services='Local DINOv2/CoTracker MPS and OpenCV; no fal, RunPod inference, R-DMesh or SkinTokens.',
                  limits=LIMITS,phases=PHASES,
                  source_times=json.loads((VIEWS/'protocol.json').read_text())['source_times'],
                  input_hashes={str(p):sha(p) for p in inputs},script_sha256=sha(Path(__file__)))
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol,'Frozen protocol changed'
    else:dump(p,protocol)


def build_bank(extract):
    rig=load_rig(CHAR/'rig/rig_data.npz')
    refs={a:cv2.imread(str(VIEWS/'rest_views'/f'v{a}.png')) for a in [0,*ANGLES]}
    items={a:anchors(rig,a,refs[a]) for a in refs}
    features={a:extract(image,f'rest_{a}') for a,image in refs.items()}
    bank=bank_features(refs,items,features)
    initial=json.loads((SEEDS/'report.json').read_text())
    for i,a in enumerate(ANGLES):
        image=read_frames(video_path(i))[0];f=extract(image,f'generated_{a}_0');points=feature_points(image)
        for row in initial[f'v{a}']['rows']:
            if row['status']!='proposal':continue
            q=int(np.linalg.norm(points-np.array(row['pixel']),axis=1).argmin())
            bank.append(dict(part=row['name'].split('_',1)[1],feature=f[q],angle=a,name=row['name']))
    return bank,refs,items


def detect(image,features,bank):
    points=feature_points(image);ip=np.rint(points).astype(int);mask=fg(image)[ip[:,1],ip[:,0]]
    sim=features@np.stack([b['feature'] for b in bank]).T
    scores=np.stack([sim[:,[i for i,b in enumerate(bank) if b['part']==part]].max(1) for part in PARTS],1)
    results=[]
    for c,part in enumerate(PARTS[:3]):
        score=scores[:,c];margin=score-np.delete(scores,c,axis=1).max(1)
        eligible=mask & (score>=LIMITS['min_cosine']) & (margin>=LIMITS['part_margin'])
        ids=list(np.flatnonzero(eligible));selected=[]
        while ids and len(selected)<LIMITS['max_candidates_per_part']:
            best=max(ids,key=lambda i:float(score[i]));selected.append(best)
            ids=[i for i in ids if np.linalg.norm(points[i]-points[best])>LIMITS['nms_px']]
        for q in selected:results.append(dict(part=part,pixel=points[q].tolist(),cosine=float(score[q]),margin=float(margin[q]),side='unknown',origin='phase_detector'))
    return results


def detections():
    prepare();feature_module.OUT=OUT
    extract=Features();bank,refs,items=build_bank(extract)
    initial=json.loads((SEEDS/'report.json').read_text());result={};control={}
    for i,a in enumerate(ANGLES):
        frames=read_frames(video_path(i));result[str(a)]={}
        for t in PHASES:
            rows=detect(frames[t],extract(frames[t],f'generated_{a}_{t}'),bank)
            if t==0:
                known=next(r for r in initial[f'v{a}']['rows'] if r['name']=='R_hand')
                rows=[r for r in rows if r['part']!='hand' or np.linalg.norm(np.array(r['pixel'])-known['pixel'])>LIMITS['bridge_px']]
                rows.insert(0,dict(part='hand',pixel=known['pixel'],side='R_inferred_from_rest',origin='frozen_initial_seed'))
            for j,row in enumerate(rows):row['id']=f'v{a}_t{t}_{j}'
            result[str(a)][str(t)]=rows
        print(a,{t:sum(r['part']=='hand' for r in result[str(a)][str(t)]) for t in PHASES},flush=True)
    # Known transform controls use the same frozen rendering/appearance challenge.
    matrix=np.array([[.88,0,34],[0,.88,45]],np.float32)
    for a,ref in refs.items():
        hsv=cv2.cvtColor(ref,cv2.COLOR_BGR2HSV);hsv[...,0]=(hsv[...,0].astype(int)+70)%180
        img=cv2.warpAffine(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),matrix,(576,576),borderValue=(235,235,235))
        rows=detect(img,extract(img,f'control_{a}'),bank)
        truth=[dict(part=r['name'].split('_',1)[1],pixel=(matrix[:,:2]@np.array(r['rest_pixel'])+matrix[:,2]).tolist()) for r in items[a] if r['status']=='available']
        for row in rows:
            same=[np.linalg.norm(np.array(row['pixel'])-p['pixel']) for p in truth if p['part']==row['part']]
            row['known_location_error_px']=float(min(same)) if same else None
        control[str(a)]=dict(rows=rows,truth=truth)
    dump(OUT/'detections.json',result);dump(OUT/'controls.json',control)


def tracking():
    prepare();data=json.loads((OUT/'detections.json').read_text())
    repo=Path.home()/'.cache/torch/hub/facebookresearch_co-tracker_main';checkpoint=Path.home()/'.cache/torch/hub/checkpoints/scaled_offline.pth'
    env=dict(os.environ,COTRACKER_CKPT=str(checkpoint),PYTORCH_ENABLE_MPS_FALLBACK='1');env['PYTHONPATH']=str(repo)+os.pathsep+env.get('PYTHONPATH','')
    for i,a in enumerate(ANGLES):
        frames=read_frames(video_path(i))
        for t in PHASES:
            rows=data[str(a)][str(t)];dest=OUT/f'v{a}'/f't{t:02d}';dest.mkdir(parents=True,exist_ok=True)
            if not rows:continue
            lo=max(0,t-LIMITS['half_window_frames']);hi=min(41,t+LIMITS['half_window_frames']+1)
            if (dest/'tracks.npz').exists():
                receipt=json.loads((dest/'receipt.json').read_text());assert sha(dest/'tracks.npz')==receipt['tracks_sha256'];continue
            # Lossless PNG-in-MOV avoids re-encoding appearance before tracking.
            video=dest/'window.mov';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'png '),10,(576,576))
            assert writer.isOpened()
            for f in frames[lo:hi]:writer.write(f)
            writer.release()
            q=dest/'queries.npz';np.savez(q,pixels=np.array([r['pixel'] for r in rows],np.float32),t=np.full(len(rows),t-lo,np.float32))
            cmd=[sys.executable,'animagic/remote/runpod_track.py','--video',str(video),'--queries',str(q),'--out',str(dest/'tracks.npz'),'--max-width','576','--device','mps','--backward']
            start=time.monotonic()
            with (dest/'tracking.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
            dump(dest/'receipt.json',dict(start=lo,end=hi,seed_frame=t,elapsed_s=time.monotonic()-start,tracks_sha256=sha(dest/'tracks.npz'),query_sha256=sha(q),video_sha256=sha(video),checkpoint_sha256=sha(checkpoint)))
        print(a,'short tracks complete',flush=True)


def assemble():
    prepare();data=json.loads((OUT/'detections.json').read_text());reports={};alltracks=[];edges=[]
    for i,a in enumerate(ANGLES):
        frames=read_frames(video_path(i));nodes=[]
        for t in PHASES:
            rows=data[str(a)][str(t)]
            if not rows:continue
            dest=OUT/f'v{a}'/f't{t:02d}';receipt=json.loads((dest/'receipt.json').read_text());lo,hi=receipt['start'],receipt['end']
            z=np.load(dest/'tracks.npz')
            for j,row in enumerate(rows):
                points=z['tracks'][:,j];vis=z['visibility'][:,j]
                audit=audit_track(frames[lo:hi],points,vis)
                # A seed is an independent proposal at its own phase, not a temporal link.
                # Keep the normal audit at every sample; bridge tests never count seed samples.
                full=np.full((41,2),np.nan);full[lo:hi]=points;mask=np.zeros(41,bool);mask[lo:hi]=audit['mask']
                node=dict(row,phase=t,points=full,mask=mask,right=row['origin']=='frozen_initial_seed')
                nodes.append(node)
                np.savez_compressed(dest/f'audit_{j}.npz',**audit,visibility=vis)
        # Unique reciprocal hand-to-hand overlap links; competing matches stay unlinked.
        for t1,t2 in zip(PHASES[:-1],PHASES[1:]):
            left=[n for n in nodes if n['phase']==t1 and n['part']=='hand'];right=[n for n in nodes if n['phase']==t2 and n['part']=='hand']
            distances=np.full((len(left),len(right)),np.inf)
            for j,n in enumerate(left):
                for k,m in enumerate(right):
                    valid=n['mask']&m['mask'];valid[t1]=False;valid[t2]=False
                    if valid.sum()>=LIMITS['bridge_min_samples']:
                        err=np.linalg.norm(n['points'][valid]-m['points'][valid],axis=1)
                        if np.percentile(err,90)<=LIMITS['bridge_px']:distances[j,k]=np.median(err)
            for j,n in enumerate(left):
                if not len(right):continue
                k=int(distances[j].argmin());value=distances[j,k]
                if not np.isfinite(value) or int(distances[:,k].argmin())!=j:continue
                row_alt=np.delete(distances[j],k);col_alt=np.delete(distances[:,k],j)
                if min(np.min(row_alt,initial=np.inf),np.min(col_alt,initial=np.inf))-value<LIMITS['bridge_margin_px']:continue
                edges.append(dict(a=n['id'],b=right[k]['id'],median_px=float(value),view=a))
        changed=True
        while changed:
            changed=False;ids={n['id']:n for n in nodes}
            for edge in [e for e in edges if e['view']==a]:
                x,y=ids[edge['a']],ids[edge['b']]
                if x['right']!=y['right']:x['right']=y['right']=True;changed=True
        rightmask=np.zeros(41,bool);anonymous=np.zeros(41,bool)
        for n in nodes:
            if n['part']=='hand':
                if n['right']:rightmask|=n['mask']
                else:anonymous|=n['mask']
        baseline=np.load(BASELINE/f'v{a}'/'track_audit.npz')['mask']
        reports[str(a)]=dict(baseline_right_frames=int(baseline.sum()),connected_right_frames=int(rightmask.sum()),
                            anonymous_hand_frames=int(anonymous.sum()),right_phase_seeds=[n['phase'] for n in nodes if n['part']=='hand' and n['right']],
                            landing_connected_frames=int(rightmask[16:].sum()),landing_anonymous_frames=int(anonymous[16:].sum()))
        for n in nodes:
            folder=OUT/'assembled';folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/(n['id']+'.npz'),points=n['points'],mask=n['mask'])
            alltracks.append({k:v for k,v in n.items() if k not in ['points','mask']})
    dump(OUT/'nodes.json',alltracks);dump(OUT/'links.json',edges);dump(OUT/'report.json',reports)
    print(json.dumps(reports,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['detect','track','assemble']);a=p.parse_args()
    {'detect':detections,'track':tracking,'assemble':assemble}[a.stage]()
