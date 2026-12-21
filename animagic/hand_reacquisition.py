"""Opt-in local feature-group recovery of missing reviewed landmark tracks.

Uses the same seeds and age budget as the baseline; no semantic hand detector.
Rotation/scale-compensated patch checks replace a single fixed-center patch.
"""
from pathlib import Path
import copy
import json

import numpy as np

from .video_observations import Preparation, read_video, _patch, _correlation, _review_video
from .authored_motion import pinned_path
from .workflow import digest


def affine_paths(frames, config, scale, points):
    import cv2
    gray=np.stack([cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames])
    policy=config.policy;window=policy.window;radius=window//2
    candidates={};stops=[];max_age=round(config.fps*policy.max_age_seconds)
    for seed in config.seeds:
        if seed.point not in points:continue
        center=np.array(seed.uv)*scale;reference=_patch(gray[seed.frame],center,window)
        x,y=np.rint(center).astype(int)
        roi=np.zeros_like(gray[0]);roi[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]=255
        # Exclude neutral background as feature centers, not anatomical inference.
        hsv=cv2.cvtColor(frames[seed.frame],cv2.COLOR_BGR2HSV)
        roi[hsv[:,:,1]<35]=0
        corners=cv2.goodFeaturesToTrack(gray[seed.frame],maxCorners=40,qualityLevel=.01,minDistance=3,mask=roi)
        if reference is None or corners is None or len(corners)<4:
            stops.append(dict(point=seed.point,seed_frame=seed.frame,reason='insufficient_local_features'));continue
        for direction in (-1,1):
            original=corners[:,0].copy();positions=original.copy();previous=seed.frame
            for frame in range(seed.frame+direction,len(gray) if direction==1 else -1,direction):
                if abs(frame-seed.frame)>max_age:break
                moved,status,_=cv2.calcOpticalFlowPyrLK(gray[previous],gray[frame],positions[:,None],None,
                    winSize=(window,window),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),minEigThreshold=1e-4)
                reason=None
                if moved is None:reason='features_lost'
                else:
                    back,back_status,_=cv2.calcOpticalFlowPyrLK(gray[frame],gray[previous],moved,None,
                        winSize=(window,window),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),minEigThreshold=1e-4)
                    if back is None:reason='features_lost'
                    else:
                        error=np.linalg.norm((back[:,0]-positions)/scale,axis=1)
                        good=(status[:,0]>0)&(back_status[:,0]>0)&np.isfinite(moved[:,0]).all(1)&(error<=policy.roundtrip_px)
                        original=original[good];positions=moved[good,0]
                        if len(positions)<4:reason='insufficient_consistent_features'
                if reason:
                    stops.append(dict(point=seed.point,seed_frame=seed.frame,frame=frame,reason=reason));break
                transform,inlier=cv2.estimateAffinePartial2D(original,positions,method=cv2.RANSAC,
                    ransacReprojThreshold=2*float(min(scale)),maxIters=500,confidence=.99,refineIters=10)
                if transform is None or int(inlier.sum())<4:reason='inconsistent_local_transform'
                else:
                    magnification=float(np.sqrt(np.linalg.det(transform[:,:2])))
                    if not .5<=magnification<=2:reason='excessive_scale_change'
                    else:
                        uv=transform[:,:2]@center+transform[:,2]
                        # Map output reference-patch pixels back into the current image.
                        sampler=transform.copy();sampler[:,2]+=transform[:,:2]@(center-radius)
                        patch=cv2.warpAffine(gray[frame],sampler,(window,window),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                        correlation=_correlation(reference,patch)
                        if correlation<policy.patch_correlation:reason='warped_appearance_changed'
                        elif not 0<=uv[0]<gray.shape[2] or not 0<=uv[1]<gray.shape[1]:reason='outside_image'
                if reason:
                    stops.append(dict(point=seed.point,seed_frame=seed.frame,frame=frame,reason=reason));break
                keep=inlier[:,0]>0;original=original[keep];positions=positions[keep];previous=frame
                candidates.setdefault((frame,seed.point),[]).append(dict(uv=(uv/scale).tolist(),
                    seed_frame=seed.frame,features=len(positions),correlation=correlation,
                    sigma_px=seed.sigma_px,scale=magnification))
    return candidates,stops


def merge_reacquisitions(baseline,candidates,points,agreement_px):
    """Fill gaps only; independent-path disagreement and shared identity stay missing."""
    result=copy.deepcopy(baseline);index={(r['frame'],r['point']):r for r in result};added=[]
    for row in result:
        if row['point'] not in points or row['state']!='gap':continue
        proposals=candidates.get((row['frame'],row['point']),[])
        if not proposals:continue
        xy=np.array([p['uv'] for p in proposals]);spread=float(np.linalg.norm(xy[:,None]-xy[None],axis=-1).max())
        if spread>agreement_px:
            row['reacquisition_rejection']='independent_paths_disagree';continue
        best=min(proposals,key=lambda p:abs(p['seed_frame']-row['frame']))
        row.update(state='proposed',uv=best['uv'],reason='local_affine_reacquisition',
                   sigma_px=max(best['sigma_px'],spread),seed_frames=[p['seed_frame'] for p in proposals],
                   correlation=best['correlation'],features=best['features'],agreement_px=spread,
                   review='pending',reacquired=True)
        added.append(row)
    # Compare simultaneously against retained observations and other new candidates.
    reject=set()
    for row in added:
        for other_name in points:
            if other_name==row['point']:continue
            other=index.get((row['frame'],other_name))
            if other and other['uv'] is not None and np.linalg.norm(np.array(row['uv'])-other['uv'])<=agreement_px:
                reject.add(row['id'])
                if other.get('reacquired'):reject.add(other['id'])
    for row in added:
        if row['id'] in reject:row.update(state='gap',uv=None,reacquisition_rejection='other_hand_ambiguous')
    return result


def reacquire_hands(config_path,baseline_path,out,points):
    config_path,baseline_path,out=map(lambda p:Path(p).resolve(),(config_path,baseline_path,out))
    config=Preparation.model_validate_json(config_path.read_text());baseline=json.loads(baseline_path.read_text())
    video=pinned_path(config.video,config_path.parent)
    if (baseline.get('kind')!='unreviewed_video_observations' or baseline['configuration']['sha256']!=digest(config_path)
            or baseline['video']['sha256']!=digest(video)):
        raise ValueError('Baseline must match the pinned preparation and source')
    if len(points)<2 or len(set(points))!=len(points) or set(points)-{s.point for s in config.seeds}:
        raise ValueError('Specify at least two distinct seeded hand identities')
    frames,scale=read_video(video,config);out.mkdir(parents=True,exist_ok=False)
    candidates,stops=affine_paths(frames,config,scale,points)
    rows=merge_reacquisitions(baseline['proposals'],candidates,points,config.policy.agreement_px)
    report=copy.deepcopy(baseline);report.update(proposals=rows,
        baseline={'path':str(baseline_path),'sha256':digest(baseline_path)},
        reacquisition={'points':points,'implementation_sha256':digest(__file__),'stopped_paths':stops,
                       'method':'Sparse foreground feature group, robust similarity transform, warped seed patch, independent-path and opposite-hand ambiguity checks.',
                       'new_proposals':sum(r.get('reacquired',False) and r['state']=='proposed' for r in rows)})
    report['counts']={s:sum(r['state']==s for r in rows) for s in ('seed','proposed','gap')}
    report['limitations']+=['Reacquisition uses the same reviewed seeds and bounded temporal windows. No semantic detector or occluded pose recovery.',
                            'Distinct hands can still swap without colliding in the image; ambiguity checks do not prove identity.']
    (out/'proposals.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    _review_video(frames,scale,rows,out,config.fps,report['phases'])
    return {'status':'needs_review','report':str(out/'proposals.json'),'new_proposals':report['reacquisition']['new_proposals'],'counts':report['counts']}
