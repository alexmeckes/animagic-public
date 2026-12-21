"""Deterministic feasibility backoff; never changes poses or acceptance thresholds."""
from pathlib import Path
import json,shutil,hashlib
import numpy as np,cv2
from solve_sam_root_trajectory import BASE,IDS,project,stats,sha,save
SOURCE=BASE/'human-roll';FIT=BASE/'human-roll-trajectory';OUT=BASE/'human-roll-trajectory-bounded'
OUT.mkdir(exist_ok=True);assert not (OUT/'output/raw').exists(),'Preserve prior output.'
meta=json.loads((SOURCE/'input.json').read_text());raw=[dict(np.load(f)) for f in sorted((SOURCE/'output/raw/1').glob('*.npz'))]
fitted=[dict(np.load(f)) for f in sorted((FIT/'output/raw/1').glob('*.npz'))]
K=np.stack([r['pred_keypoints_3d'] for r in raw]);C=np.stack([r['pred_cam_t'] for r in raw]);N=np.stack([r['pred_cam_t'] for r in fitted]);Q=np.stack([r['pred_keypoints_2d'] for r in raw]);f=float(raw[0]['focal_length']);center=np.array([meta['width']/2,meta['height']/2]);T=len(raw)
assert all(np.array_equal(v,fitted[i][k]) for i,r in enumerate(raw) for k,v in r.items() if k not in ['pred_cam_t','pred_keypoints_2d'])
def feasible(a):
 shift=np.linalg.norm(project(K,C+a*(N-C),f,center)-Q,axis=-1)
 return np.percentile(shift,95)<=3 and shift.max()<=10
lo,hi=0.,1.
if feasible(hi):lo=hi
else:
 for _ in range(40):
  mid=(lo+hi)/2
  if feasible(mid):lo=mid
  else:hi=mid
alpha=lo*.999 if lo<1 else lo
result=(C+alpha*(N-C)).astype(C.dtype);newQ=project(K,result,f,center);shift=np.linalg.norm(newQ-Q,axis=-1)
prior=json.loads((FIT/'metrics.json').read_text());n=np.array(prior['plane']['normal']);h=prior['plane']['offset'];V=np.stack([r['pred_vertices'] for r in raw]);lowest=np.einsum('tvk,k->tv',V,n).min(1)
faces=np.load(SOURCE/'output/faces.npy');masks=[]
for old in prior['silhouette']['samples']:
 i=old['frame'];row=dict(frame=i,before=old['before'])
 mask=cv2.imread(str(SOURCE/'output/masks'/f'{i:08d}.png'),0);mask=cv2.resize(mask,(meta['width']//2,meta['height']//2),interpolation=cv2.INTER_NEAREST)>0
 points=V[i]+result[i];px=np.round((points[:,:2]/points[:,2:]*f+center)*.5).astype(np.int32);raster=np.zeros(mask.shape,np.uint8)
 for tri in px[faces]:cv2.fillConvexPoly(raster,tri,1)
 row['after']=float(np.logical_and(raster>0,mask).sum()/np.logical_or(raster>0,mask).sum());masks.append(row)
before_depth=abs(np.diff(C[:,2]));after_depth=abs(np.diff(result[:,2]));before_floor=lowest+C@n-h;after_floor=lowest+result@n-h
checks=dict(solver_converged=prior['solver']['success'],depth_step_reduced_70pct=bool(after_depth.max()<=.3*before_depth.max()),depth_step_below_005=bool(after_depth.max()<=.05),projection_p95=bool(np.percentile(shift,95)<=3),projection_max=bool(shift.max()<=10),silhouette_mean=bool(np.mean([r['after']-r['before'] for r in masks])>=-.01),silhouette_worst=bool(min(r['after']-r['before'] for r in masks)>=-.03),support_residual=bool(abs(after_floor).max()<=abs(before_floor).max()+.01),bounded_translation=bool(np.linalg.norm(result-C,axis=-1).max()<=.35))
report=dict(source_sha256=sha(SOURCE/'input.mp4'),unbounded_review_sha256=sha(FIT/'metrics.json'),alpha=float(alpha),method='Largest global step from raw to solved root satisfying original 3px p95 / 10px max projection limits, with 0.1% numerical margin. No solver rerun, per-frame clipping, pose change or relaxed thresholds.',depth_step=dict(before=stats(before_depth),after=stats(after_depth)),root_step=dict(before=stats(np.linalg.norm(np.diff(C,axis=0),axis=1)),after=stats(np.linalg.norm(np.diff(result,axis=0),axis=1))),translation_change=stats(np.linalg.norm(result-C,axis=-1)),projection_shift_pixels=stats(shift),support_residual=dict(before=stats(abs(before_floor)),after=stats(abs(after_floor))),silhouette=dict(samples=masks,mean_before=float(np.mean([r['before'] for r in masks])),mean_after=float(np.mean([r['after'] for r in masks]))),checks=checks,numeric_candidate_pass=all(checks.values()),limits='Explicit feasible-step follow-up after soft objective missed declared image bounds; previous rejected fit retained. Same scene/contact assumptions and unknown true depth; independent visual review still required.')
save(OUT/'metrics.json',report);save(OUT/'root-series.json',dict(before=C.tolist(),after=result.tolist()))
folder=OUT/'output/raw/1';folder.mkdir(parents=True)
for i,r in enumerate(raw):
 d=dict(r);d['pred_cam_t']=result[i];d['pred_keypoints_2d']=newQ[i].astype(r['pred_keypoints_2d'].dtype);np.savez_compressed(folder/f'{i:08d}.npz',**d)
for name in ['input.mp4','input.json','source-review.json']:shutil.copy2(SOURCE/name,OUT/name)
shutil.copy2(SOURCE/'output/faces.npy',OUT/'output/faces.npy');(OUT/'source-frames').symlink_to(SOURCE/'source-frames',target_is_directory=True);(OUT/'output/masks').symlink_to(SOURCE/'output/masks',target_is_directory=True)
save(OUT/'raw-manifest.json',{str(p.relative_to(OUT)):sha(p) for p in sorted(folder.glob('*.npz'))})
print(json.dumps({k:v for k,v in report.items() if k!='silhouette'},indent=2))
