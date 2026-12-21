"""Bounded local root solve: frozen body, image-preservation prior, inferred support plane.

Mask overlap is held-out image evidence. SAM projections are explicitly predictions,
not independently tracked landmarks. No GPU, pose changes, or global-default promotion.
"""
from pathlib import Path
import argparse, hashlib, json, shutil, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/out/sam_body4d'
OUT=BASE/'human-roll-trajectory'
IDS=np.array([0,3,4,5,6,7,8,9,10,11,12,13,14,41,62,69])
PARAMS=dict(pixel_sigma=3.,support_sigma=.015,acceleration_sigma=[10.,10.,2.],translation_sigma=.5,depth_reference_sigma=.3,stationary_sigma=.01,max_nfev=120)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def stats(x):return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))
def project(K,C,f,center):
 p=K+C[:,None];return p[:,:,:2]/p[:,:,2:]*f+center

def solve(K,C,Q,f,center,n,h,lowest,feet,still,fps,support_weights=None):
 T,J=K.shape[:2]
 support_weights=np.ones(T) if support_weights is None else np.asarray(support_weights,float)
 assert support_weights.shape==(T,) and np.isfinite(support_weights).all() and np.all((support_weights>=0)&(support_weights<=1))
 anchor_pairs=[(a,t) for a,b in still for t in range(a+1,b)]
 count=2*T*J+T+3*(T-2)+3*T+T+3*len(anchor_pairs)
 sp=lil_matrix((count,3*T),dtype=np.int8);r=0
 for t in range(T):sp[r:r+2*J,3*t:3*t+3]=1;r+=2*J
 for t in range(T):sp[r,3*t:3*t+3]=1;r+=1
 for t in range(T-2):
  for a in range(3):sp[r,3*t+a:3*(t+3)+a:3]=1;r+=1
 for t in range(T):
  for a in range(3):sp[r,3*t+a]=1;r+=1
 for t in range(T):sp[r,3*t+2]=1;r+=1
 for a,t in anchor_pairs:
  for axis in range(3):sp[r,3*t+axis]=1;sp[r,3*a+axis]=1;r+=1
 assert r==count
 zref=np.linspace(np.median(C[:8,2]),np.median(C[-8:,2]),T)
 def residual(x):
  c=x.reshape(T,3)
  values=[((project(K,c,f,center)-Q)/PARAMS['pixel_sigma']).ravel(),
    support_weights*(c@n+lowest-h)/PARAMS['support_sigma'],
    (np.diff(c,n=2,axis=0)*fps**2/np.array(PARAMS['acceleration_sigma'])).ravel(),
    ((c-C)/PARAMS['translation_sigma']).ravel(),
    (c[:,2]-zref)/PARAMS['depth_reference_sigma']]
  if anchor_pairs:values.append(np.concatenate([(c[t]+feet[t]-c[a]-feet[a])/PARAMS['stationary_sigma'] for a,t in anchor_pairs]))
  return np.concatenate(values)
 low=np.tile([-np.inf,-np.inf,.5],T)
 result=least_squares(residual,C.ravel(),jac_sparsity=sp.tocsr(),bounds=(low,np.inf),loss='soft_l1',f_scale=1.,max_nfev=PARAMS['max_nfev'],ftol=1e-7,xtol=1e-7,gtol=1e-7)
 return result.x.reshape(T,3),dict(success=bool(result.success),status=int(result.status),nfev=result.nfev,cost=float(result.cost),optimality=float(result.optimality),message=result.message)

def controls():
 folder=OUT/'controls';folder.mkdir(parents=True,exist_ok=True)
 z=np.load(ROOT/'experiments/out/motion_first_diagnostic/known_run/human.npz');P=z['position'];local=P-P[:,0,None]
 K=local@np.array([[0,0,1],[-1,0,0],[0,-1,0]])
 T=len(K);n=np.array([0.,-1,0]);lowest=(K@n).min(1);h=-1.;feet=K[:,[4,8]].mean(1)
 rows=[]
 for label,travel in [('sideways',.03),('depth_travel',.8)]:
  truth=np.column_stack([np.linspace(-1,1,T),lowest-h,6+np.linspace(0,travel,T)])
  Q=project(K,truth,1995.,np.array([958,540]))
  for noise in [False,True]:
   guess=truth.copy()
   if noise:
    guess[:,2]+=.13*np.sin(np.arange(T)*2.17);guess[:,:2]+=.025*np.sin(np.arange(T)[:,None]*1.73)
   fit,result=solve(K,guess,Q,1995.,np.array([958,540]),n,h,lowest,feet,[],float(z['fps']))
   before=np.linalg.norm(guess-truth,axis=1);after=np.linalg.norm(fit-truth,axis=1)
   rows.append(dict(case=label,noisy=noise,result=result,before_error=stats(before),after_error=stats(after),pass_check=bool(result['success'] and after.max()<(.03 if noise else .01))))
   np.savez_compressed(folder/f'{label}-{noise}.npz',truth=truth,input=guess,output=fit)
 report=dict(cases=rows,passed=all(r['pass_check'] for r in rows),limits='Synthetic camera/support placements of saved known-run articulation; exact projected joints supplied as observations. Tests optimizer/root recovery, not real-video observations, gravity estimation or arbitrary contact.')
 save(folder/'review.json',report);print(json.dumps(report,indent=2));return report

def mat_normal(f,center):
 # Agent-observed top-face corners in original 1916x1080 source frame zero.
 p=np.array([[390,839,1],[1519,839,1],[1476,791,1],[443,790,1]],float)
 vp1=np.cross(np.cross(p[0],p[1]),np.cross(p[3],p[2]))
 vp2=np.cross(np.cross(p[0],p[3]),np.cross(p[1],p[2]))
 horizon=np.cross(vp1,vp2);intr=np.array([[f,0,center[0]],[0,f,center[1]],[0,0,1]])
 n=intr.T@horizon;n/=np.linalg.norm(n)
 if n[1]>0:n=-n
 return n,p[:,:2]

def build(case):
 source=BASE/('human-roll' if case=='roll' else 'human-fall-root')
 dest=OUT if case=='roll' else OUT/'fall-regression'
 dest.mkdir(parents=True,exist_ok=True);assert not (dest/'output/raw').exists(),'Preserve prior candidate; no retry/sweep.'
 meta=json.loads((source/'input.json').read_text());raw=[dict(np.load(f)) for f in sorted((source/'output/raw/1').glob('*.npz'))];T=len(raw);assert T==meta['frames']
 import cv2
 im=cv2.imread(str(source/'source-frames/0000.jpg'));height,width=im.shape[:2];center=np.array([width/2,height/2]);f=float(raw[0]['focal_length'])
 C=np.stack([r['pred_cam_t'] for r in raw]);K=np.stack([r['pred_keypoints_3d'] for r in raw]);V=np.stack([r['pred_vertices'] for r in raw]);Q=np.stack([r['pred_keypoints_2d'] for r in raw])
 assert np.max(np.linalg.norm(project(K,C,f,center)-Q,axis=-1))<.01
 if case=='roll':
  n,corners=mat_normal(f,center);plane_evidence=dict(corners_xy=corners.tolist(),source_frame=0,method='Opposite top mat edges define vanishing line; K^T maps horizon to camera normal. Planar parallel-edged mat is an assumption, not ground calibration.')
  still=[(0,8),(132,T)]
 else:
  old=json.loads((source/'inferred-ground.json').read_text());n=np.array(old['camera_normal']);plane_evidence=dict(method='Existing fall inferred support normal, fitted from predicted surfaces; not independent scene calibration. Ground offset recalibrated to opening lower envelope for same objective.',prior_file_sha256=sha(source/'inferred-ground.json'));still=[(0,8)]
 lowest=np.einsum('tvk,k->tv',V,n).min(1);h=float(np.median(lowest[:8]+C[:8]@n))
 feet=K[:,[15,16,17,18,19,20]].mean(1)
 result,solver=solve(K[:,IDS],C,Q[:,IDS],f,center,n,h,lowest,feet,still,meta['fps'])
 newQ=project(K,result,f,center);delta=result-C
 before_step=np.linalg.norm(np.diff(C,axis=0),axis=1);after_step=np.linalg.norm(np.diff(result,axis=0),axis=1)
 before_depth=abs(np.diff(C[:,2]));after_depth=abs(np.diff(result[:,2]));shift=np.linalg.norm(newQ-Q,axis=-1)
 before_floor=lowest+C@n-h;after_floor=lowest+result@n-h
 masks=[];faces=np.load(source/'output/faces.npy');sample=sorted(set(np.linspace(0,T-1,20).round().astype(int).tolist()+([34,35,36,43,48,52,55,60] if case=='roll' else [62,64,96])))
 for i in sample:
  mask=cv2.imread(str(source/'output/masks'/f'{i:08d}.png'),0);mask=cv2.resize(mask,(width//2,height//2),interpolation=cv2.INTER_NEAREST)>0
  row=dict(frame=i)
  for name,c in [('before',C[i]),('after',result[i])]:
   points=V[i]+c;px=np.round((points[:,:2]/points[:,2:]*f+center)*.5).astype(np.int32)
   raster=np.zeros(mask.shape,np.uint8)
   for tri in px[faces]:cv2.fillConvexPoly(raster,tri,1)
   row[name]=float(np.logical_and(raster>0,mask).sum()/np.logical_or(raster>0,mask).sum())
  masks.append(row)
 checks=dict(solver_converged=solver['success'],depth_step_reduced_70pct=bool(after_depth.max()<=.3*before_depth.max()),depth_step_below_005=bool(after_depth.max()<=.05),projection_p95=bool(np.percentile(shift,95)<=3),projection_max=bool(shift.max()<=10),silhouette_mean=bool(np.mean([r['after']-r['before'] for r in masks])>=-.01),silhouette_worst=bool(min(r['after']-r['before'] for r in masks)>=-.03),support_residual=bool(abs(after_floor).max()<=abs(before_floor).max()+.01),bounded_translation=bool(np.linalg.norm(delta,axis=-1).max()<=.35))
 metrics=dict(case=case,frames=T,source_sha256=sha(source/'input.mp4'),solver=solver,parameters=PARAMS,plane=dict(normal=n.tolist(),offset=h,evidence=plane_evidence,limits='Lowest fixed body surface models continuous support; may select an erroneous hand/toe. It is a fitting prior, not independent contact validation. No feet pinning during roll.'),stationary_intervals=still,translation_change=stats(np.linalg.norm(delta,axis=-1)),root_step=dict(before=stats(before_step),after=stats(after_step)),depth_step=dict(before=stats(before_depth),after=stats(after_depth)),projection_shift_pixels=stats(shift),support_residual=dict(before=stats(abs(before_floor)),after=stats(abs(after_floor))),silhouette=dict(samples=masks,mean_before=float(np.mean([r['before'] for r in masks])),mean_after=float(np.mean([r['after'] for r in masks]))),checks=checks,numeric_candidate_pass=all(checks.values()),limits='Frozen pose experiment. SAM projected landmarks preserve the prior fit; they are not independent observations. Actual video masks are held out for image validation. Root change cap is for this new scene-constrained solve, not a relaxation/approval of the rejected .03-unit smoother. No calibrated depth truth or general default.')
 save(dest/'metrics.json',metrics);save(dest/'root-series.json',dict(before=C.tolist(),after=result.tolist()))
 folder=dest/'output/raw/1';folder.mkdir(parents=True)
 for i,r in enumerate(raw):
  d=dict(r);d['pred_cam_t']=result[i].astype(r['pred_cam_t'].dtype);d['pred_keypoints_2d']=newQ[i].astype(r['pred_keypoints_2d'].dtype);np.savez_compressed(folder/f'{i:08d}.npz',**d)
 for name in ['input.mp4','input.json','source-review.json']:shutil.copy2(source/name,dest/name)
 shutil.copy2(source/'output/faces.npy',dest/'output/faces.npy')
 (dest/'source-frames').symlink_to(source/'source-frames',target_is_directory=True);(dest/'output/masks').symlink_to(source/'output/masks',target_is_directory=True)
 save(dest/'raw-manifest.json',{str(p.relative_to(dest)):sha(p) for p in sorted(folder.glob('*.npz'))})
 print(json.dumps({k:v for k,v in metrics.items() if k not in ['silhouette','plane']},indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['controls','roll','fall']);a=p.parse_args()
 OUT.mkdir(exist_ok=True)
 if a.stage=='controls':controls()
 else:
  assert json.loads((OUT/'controls/review.json').read_text())['passed'],'Control failed; do not fit real cases.'
  build(a.stage)
