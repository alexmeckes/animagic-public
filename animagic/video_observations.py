"""Local, reviewable point propagation and plain-background phase proposals.

No semantic pose detector, hidden-side synthesis or automatic fit admission.
The inputs identify landmarks; optical flow only proposes their propagation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .authored_motion import Strict, Pinned, Point, pinned_path
from .workflow import digest


class Policy(Strict):
    max_width: int = Field(default=640, ge=128, le=1920)
    max_age_seconds: float = Field(default=1, gt=0, le=5)
    roundtrip_px: float = Field(default=1.5, gt=0)
    agreement_px: float = Field(default=12, gt=0)
    patch_correlation: float = Field(default=.55, ge=-1, le=1)
    window: int = Field(default=31, ge=7, le=101)

    @model_validator(mode='after')
    def odd_window(self):
        if self.window % 2 != 1: raise ValueError('Tracking window must be odd')
        return self


class Preparation(Strict):
    version: Literal[1] = 1
    video: Pinned
    frames: int = Field(ge=2)
    fps: float = Field(gt=0)
    native_resolution: tuple[int, int]
    seeds: list[Point] = Field(min_length=1)
    reserved_frames: list[int] = Field(default_factory=list)
    policy: Policy = Field(default_factory=Policy)
    phase_mode: Literal['none', 'plain-background-jump'] = 'none'
    assumptions: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def checked_seeds(self):
        W,H = self.native_resolution
        if min(W,H) < 1: raise ValueError('Invalid source resolution')
        if any(t < 0 or t >= self.frames for t in self.reserved_frames):
            raise ValueError('Reserved frame outside video')
        if len({(s.frame,s.point) for s in self.seeds}) != len(self.seeds):
            raise ValueError('Duplicate seed')
        if any(s.split != 'fit' or s.frame in self.reserved_frames for s in self.seeds):
            raise ValueError('Reserved observations cannot seed tracking')
        if any(s.frame >= self.frames or not 0 <= s.uv[0] < W or not 0 <= s.uv[1] < H for s in self.seeds):
            raise ValueError('Seed outside source')
        return self


def read_video(path, config):
    import cv2
    cap = cv2.VideoCapture(str(path)); frames=[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not np.isclose(fps,config.fps,rtol=1e-5): raise ValueError('Video FPS differs from preparation')
        W,H=config.native_resolution
        scale=min(1.,config.policy.max_width/W)
        width,height=round(W*scale),round(H*scale)
        while True:
            ok,frame=cap.read()
            if not ok: break
            if frame.shape[:2] != (H,W): raise ValueError('Video resolution differs from preparation')
            frames.append(cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA))
        if len(frames) != config.frames: raise ValueError('Video frame count differs from preparation')
        return np.stack(frames), np.array([width/W,height/H])
    finally: cap.release()


def _patch(image, point, window):
    import cv2
    x,y=point;radius=window//2
    if not radius <= x < image.shape[1]-radius or not radius <= y < image.shape[0]-radius:
        return None
    return cv2.getRectSubPix(image,(window,window),(float(x),float(y))).astype(float)


def _correlation(a,b):
    if a is None or b is None: return -1.
    a=a-a.mean();b=b-b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
    return float((a*b).sum()/den) if den > 1e-6 else -1.


def propagate(frames, config, scale):
    """Every path stops at its first failed check; no interpolation across loss."""
    import cv2
    gray=np.stack([cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames])
    policy=config.policy; proposals={};stops=[]
    max_age=round(config.fps*policy.max_age_seconds)
    for seed in config.seeds:
        start=np.asarray(seed.uv)*scale
        reference=_patch(gray[seed.frame],start,policy.window)
        for direction in (-1,1):
            position=start.astype(np.float32);previous=seed.frame;max_fb=0.
            for frame in range(seed.frame+direction, len(gray) if direction==1 else -1,direction):
                if abs(frame-seed.frame)>max_age: break
                point=position.reshape(1,1,2)
                moved,status,_=cv2.calcOpticalFlowPyrLK(gray[previous],gray[frame],point,None,
                    winSize=(policy.window,policy.window),maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),minEigThreshold=1e-4)
                reason=None;fb=None;correlation=None
                if moved is None or not status[0,0] or not np.isfinite(moved).all(): reason='lost_feature'
                else:
                    back,back_status,_=cv2.calcOpticalFlowPyrLK(gray[frame],gray[previous],moved,None,
                        winSize=(policy.window,policy.window),maxLevel=3,
                        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),minEigThreshold=1e-4)
                    fb=float(np.linalg.norm((back[0,0]-position)/scale)) if back is not None and back_status[0,0] and np.isfinite(back).all() else float('inf')
                    correlation=_correlation(reference,_patch(gray[frame],moved[0,0],policy.window))
                    if fb>policy.roundtrip_px: reason='roundtrip_disagreement'
                    elif correlation<policy.patch_correlation: reason='appearance_changed'
                if reason:
                    stops.append(dict(point=seed.point,seed_frame=seed.frame,frame=frame,direction=direction,reason=reason))
                    break
                position=moved[0,0];previous=frame;max_fb=max(max_fb,fb)
                proposals.setdefault((frame,seed.point),[]).append(dict(uv=(position/scale).tolist(),
                    seed_frame=seed.frame,correlation=correlation,max_roundtrip_px=max_fb,
                    sigma_px=seed.sigma_px))
    seeds={(s.frame,s.point):s for s in config.seeds}
    rows=[]
    for name in sorted({s.point for s in config.seeds}):
        for frame in range(config.frames):
            key=(frame,name);candidates=proposals.get(key,[])
            row=dict(id=f'{name}:{frame}',point=name,frame=frame,
                     reserved=frame in config.reserved_frames,review='pending')
            if key in seeds:
                s=seeds[key];row.update(state='seed',uv=list(s.uv),sigma_px=s.sigma_px,seed_frames=[frame],evidence=s.evidence)
            elif candidates:
                xy=np.array([c['uv'] for c in candidates])
                disagreement=float(np.linalg.norm(xy[:,None]-xy[None],axis=-1).max())
                best=min(candidates,key=lambda c:abs(c['seed_frame']-frame))
                row.update(state='proposed' if disagreement<=policy.agreement_px else 'gap',
                           uv=best['uv'] if disagreement<=policy.agreement_px else None,
                           reason='flow_consistent' if disagreement<=policy.agreement_px else 'seed_disagreement',
                           sigma_px=max(best['sigma_px'],disagreement),seed_frames=[c['seed_frame'] for c in candidates],
                           agreement_px=disagreement,correlation=best['correlation'],roundtrip_px=best['max_roundtrip_px'])
            else:row.update(state='gap',uv=None,reason='no_surviving_track')
            rows.append(row)
    return rows,stops


def intervals(mask):
    edge=np.diff(np.r_[False,np.asarray(mask,bool),False].astype(int))
    return [(int(a),int(b-1)) for a,b in zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1))]


def phase_proposals(frames,fps):
    """Image-space jump hypothesis for one colored actor on a fixed bright background.

    First/last 0.25s are assumed grounded; that assumption must be reviewed.
    Ground registration varies linearly between ends (perspective/root drift).
    """
    import cv2
    masks=[];bottom=[];tops=[];areas=[]
    for frame in frames:
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        mask=((hsv[:,:,1]>40)|(hsv[:,:,2]<105)).astype(np.uint8)
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
        if n<2: return dict(status='unavailable',reason='foreground_missing',events=[])
        # Keep major components, including a disconnected second boot. The
        # plain-background, single-actor precondition excludes scene objects.
        biggest=stats[1:,cv2.CC_STAT_AREA].max()
        keep=np.flatnonzero(stats[:,cv2.CC_STAT_AREA]>=max(8,biggest*.005));keep=keep[keep!=0]
        mask=np.isin(labels,keep);y=np.flatnonzero(mask.any(1))
        masks.append(mask);bottom.append(float(y[-1]));tops.append(float(y[0]));areas.append(int(mask.sum()))
    bottom=np.array(bottom);tops=np.array(tops);area=np.array(areas)
    if area.min()/area.max()<.4: return dict(status='unavailable',reason='foreground_inconsistent',events=[])
    n=max(2,round(fps*.25));ground=np.linspace(np.median(bottom[:n]),np.median(bottom[-n:]),len(bottom))
    threshold=max(3.,float(np.median(bottom-tops)*.03))
    lift=ground-bottom;air=lift>threshold
    flights=[(a,b) for a,b in intervals(air) if b-a+1>=max(3,round(fps*.125)) and a>0 and b<len(frames)-1]
    events=[]
    for a,b in flights:
        apex=a+int(np.argmax(lift[a:b+1]));margin=max(2,round(fps*.0833))
        for name,f in [('takeoff',a),('apex',apex),('landing',b+1)]:
            events.append(dict(name=name,frame=f,interval=[max(0,f-margin),min(len(frames)-1,f+margin)],
                               evidence='image-space silhouette lift',status='needs_review'))
    # Activity uses foreground pixel differences, normalized by foreground area.
    gray=np.array([cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames],float)
    activity=np.r_[0.,[float(np.abs(gray[i]-gray[i-1])[masks[i]|masks[i-1]].mean()/255) for i in range(1,len(gray))]]
    quiet=activity<.008;settle=None
    # Only label a final quiet tail, never a brief pause before takeoff.
    if quiet[-1]:
        a,b=intervals(quiet)[-1]
        if b-a+1>=max(4,round(fps*.25)) and a>0:
            settle=a;events.append(dict(name='settle',frame=a,interval=[max(0,a-2),min(len(frames)-1,a+2)],
                                       evidence='terminal low image activity',status='needs_review'))
    return dict(status='needs_review',events=events,flight_intervals=flights,
                signals=dict(bottom_y=bottom.tolist(),ground_y=ground.tolist(),lift_px=lift.tolist(),
                             lift_threshold_px=threshold,activity=activity.tolist()),
                assumptions=['One colored/dark actor on a bright neutral background; fixed camera.',
                             'First and last quarter-second are grounded.',
                             'Silhouette height is a projection proxy, not measured 3D foot contact.'],
                unknowns=['Crouch timing, per-foot contacts, depth, root travel versus camera motion.',
                          'Intervals are heuristic review windows, not calibrated confidence intervals.'])


def prepare_observations(config_path,out):
    config_path,out=Path(config_path).resolve(),Path(out).resolve()
    config=Preparation.model_validate_json(config_path.read_text())
    video=pinned_path(config.video,config_path.parent)
    frames,scale=read_video(video,config)
    out.mkdir(parents=True,exist_ok=False)
    rows,stops=propagate(frames,config,scale)
    phases=phase_proposals(frames,config.fps) if config.phase_mode!='none' else {'status':'not_requested','events':[]}
    report=dict(version=1,kind='unreviewed_video_observations',status='needs_review',
                video={'path':str(video),'sha256':digest(video)},
                configuration={'path':str(config_path),'sha256':digest(config_path)},
                implementation_sha256=digest(__file__),frames=config.frames,fps=config.fps,
                native_resolution=config.native_resolution,reserved_frames=config.reserved_frames,
                policy=config.policy.model_dump(),assumptions=config.assumptions,
                seeds=len(config.seeds),proposals=rows,stopped_paths=stops,phases=phases,
                counts={s:sum(r['state']==s for r in rows) for s in ('seed','proposed','gap')},
                limitations=['Optical-flow consistency is not semantic identity or calibrated confidence.',
                             'Surface centers/extrema can move across material points when the actor turns.',
                             'No missing limbs are inferred. All non-seed points need review before fitting.',
                             'Phase proposals never modify an action recipe automatically.'],services_used=[])
    (out/'proposals.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    _review_video(frames,scale,rows,out,config.fps,phases)
    return {'status':'needs_review','report':str(out/'proposals.json'),'preview':str(out/'review.mp4'),
            'counts':report['counts'],'phase_events':phases['events']}


def _review_video(frames,scale,rows,out,fps,phases):
    import cv2
    import subprocess
    by_frame={f:[r for r in rows if r['frame']==f] for f in range(len(frames))}
    h,w=frames[0].shape[:2];writer=cv2.VideoWriter(str(out/'review.avi'),cv2.VideoWriter_fourcc(*'MJPG'),fps,(w,h+40))
    if not writer.isOpened(): raise RuntimeError('Cannot write observation review video')
    keyframes=set(np.linspace(0,len(frames)-1,12).astype(int));sheet=[]
    try:
        for f,frame in enumerate(frames):
            canvas=np.full((h+40,w,3),255,np.uint8);canvas[40:]=frame
            cv2.putText(canvas,f'Frame {f} | green: seed / amber: proposal / red: missing',(8,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1)
            missing=[]
            for row in by_frame[f]:
                if row['uv'] is None:missing.append(row['point']);continue
                x,y=np.rint(np.array(row['uv'])*scale).astype(int);y+=40
                color=(30,150,0) if row['state']=='seed' else (0,150,240)
                cv2.circle(canvas,(x,y),4,color,2);cv2.putText(canvas,row['point'],(x+5,y),cv2.FONT_HERSHEY_SIMPLEX,.35,color,1)
            cv2.putText(canvas,'Missing: '+', '.join(missing),(8,32),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,180),1)
            writer.write(canvas)
            if f in keyframes:sheet.append(canvas)
    finally:writer.release()
    subprocess.run(['ffmpeg','-y','-v','error','-i',str(out/'review.avi'),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(out/'review.mp4')],check=True)
    (out/'review.avi').unlink()
    # Contact sheet is useful even when video playback is not available.
    while len(sheet)%3:sheet.append(np.full_like(sheet[0],255))
    cv2.imwrite(str(out/'review-sheet.jpg'),np.concatenate([np.concatenate(sheet[i:i+3],1) for i in range(0,len(sheet),3)],0))


def admit_observations(proposals_path,decisions_path,out):
    """Explicit reviewed IDs -> strict fitter observations; no implicit bulk approval."""
    proposals_path,decisions_path,out=map(Path,(proposals_path,decisions_path,out))
    data=json.loads(proposals_path.read_text());decisions=json.loads(decisions_path.read_text())
    if data.get('kind')!='unreviewed_video_observations':raise ValueError('Not a proposal report')
    if decisions.get('proposals_sha256')!=digest(proposals_path):raise ValueError('Review refers to changed proposals')
    if not decisions.get('reviewer','').strip() or not decisions.get('reason','').strip():
        raise ValueError('Explicit reviewer and concrete review reason required')
    if digest(data['video']['path'])!=data['video']['sha256']:raise ValueError('Source changed since review')
    rows={r['id']:r for r in data['proposals']};ids=decisions.get('accepted_ids',[])
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Specify unique reviewed proposal IDs')
    labels=[]
    for key in ids:
        row=rows.get(key)
        if row is None or row['state']=='gap' or row['reserved'] or row['frame'] in data['reserved_frames']:
            raise ValueError(f'Cannot admit missing, unknown or reserved observation: {key}')
        point=Point(frame=row['frame'],point=row['point'],uv=row['uv'],sigma_px=row['sigma_px'],split='fit',
                    evidence=f"Reviewed {row['state']} from optical-flow preparation; {decisions['reviewer']}: {decisions['reason']}")
        labels.append(point.model_dump())
    result=dict(labels=labels,reviewer=decisions['reviewer'],reason=decisions['reason'],
                video=data['video'],proposals_sha256=digest(proposals_path),decisions_sha256=digest(decisions_path),
                limitations=data['limitations'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    return {'annotations':str(out.resolve()),'reviewed_fit_observations':len(labels),'phase_changes':False}
