"""Same clip position objective, with source-reviewed airborne support exclusions."""
from pathlib import Path
import sys,json,shutil
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'experiments'))
from solve_sam_root_trajectory import solve,project,stats,sha,save,PARAMS,IDS
BASE=ROOT/'experiments/out/sam_body4d';SOURCE=BASE/'human-jump-turn';FIT=BASE/'human-jump-turn-trajectory';OUT=BASE/'human-jump-turn-trajectory-bounded'
def stage(d,raw,C,Q):
 folder=d/'output/raw/1';folder.mkdir(parents=True)
 for i,r in enumerate(raw):
  v=dict(r);v['pred_cam_t']=C[i].astype(r['pred_cam_t'].dtype);v['pred_keypoints_2d']=Q[i].astype(r['pred_keypoints_2d'].dtype);np.savez_compressed(folder/f'{i:08d}.npz',**v)
 for name in ['input.mp4','input.json','source-review.json']:shutil.copy2(SOURCE/name,d/name)
 shutil.copy2(SOURCE/'output/faces.npy',d/'output/faces.npy');(d/'source-frames').symlink_to(SOURCE/'source-frames',target_is_directory=True);(d/'output/masks').symlink_to(SOURCE/'output/masks',target_is_directory=True)
 save(d/'raw-manifest.json',{str(p.relative_to(d)):sha(p) for p in sorted(folder.glob('*.npz'))})
def main():
 assert json.loads((SOURCE/'support-control.json').read_text())['synthetic_flight_pass']
 for d in [FIT,OUT]:d.mkdir(exist_ok=True);assert not (d/'output/raw').exists(),'No implicit rerun or overwrite'
 meta=json.loads((SOURCE/'input.json').read_text());phases=json.loads((SOURCE/'source-phases.json').read_text());assert phases['source_sha256']==sha(SOURCE/'input.mp4')
 raw=[dict(np.load(p)) for p in sorted((SOURCE/'output/raw/1').glob('*.npz'))];T=len(raw);assert T==meta['frames'];f=float(raw[0]['focal_length']);center=np.array([meta['width']/2,meta['height']/2]);C=np.stack([r['pred_cam_t'] for r in raw]);K=np.stack([r['pred_keypoints_3d'] for r in raw]);Q=np.stack([r['pred_keypoints_2d'] for r in raw]);V=np.stack([r['pred_vertices'] for r in raw]);faces=np.load(SOURCE/'output/faces.npy')
 # Same planar mat corner inference as roll; coordinates reviewed in this source.
 corners=np.array([[395,839,1],[1520,837,1],[1477,794,1],[444,794,1]],float)
 vp1=np.cross(np.cross(corners[0],corners[1]),np.cross(corners[3],corners[2]));vp2=np.cross(np.cross(corners[0],corners[3]),np.cross(corners[1],corners[2]));horizon=np.cross(vp1,vp2);n=np.array([[f,0,center[0]],[0,f,center[1]],[0,0,1]]).T@horizon;n/=np.linalg.norm(n)
 if n[1]>0:n=-n
 lowest=np.einsum('tvk,k->tv',V,n).min(1);h=float(np.median(lowest[:8]+C[:8]@n));w=np.ones(T)
 for a,b in phases['support_excluded_intervals']:w[a:b]=0
 protocol=json.loads((SOURCE/'position-trial-plan.json').read_text());protocol.update(source_sha256=sha(SOURCE/'input.mp4'),source_phases_sha256=sha(SOURCE/'source-phases.json'),solver_sha256=sha(ROOT/'experiments/solve_sam_root_trajectory.py'),script_sha256=sha(Path(__file__)),plane=dict(normal=n.tolist(),offset=h,corners=corners[:,:2].tolist()),parameters=PARAMS)
 save(FIT/'protocol.json',protocol)
 result,sol=solve(K[:,IDS],C,Q[:,IDS],f,center,n,h,lowest,K[:,[15,16,17,18,19,20]].mean(1),phases['stationary_intervals'],meta['fps'],support_weights=w)
 def feasible(a):
  shift=np.linalg.norm(project(K,C+a*(result-C),f,center)-Q,axis=-1)
  return np.percentile(shift,95)<=3 and shift.max()<=10
 lo,hi=0.,1.
 if feasible(hi):lo=1.
 else:
  for _ in range(40):
   m=(lo+hi)/2
   if feasible(m):lo=m
   else:hi=m
 alpha=lo*.999 if lo<1 else 1.
 samples=sorted(set(np.linspace(0,T-1,20).round().astype(int).tolist()+[61,64,68,72,74,81,84,88,92,97,100]))
 before_depth=abs(np.diff(C[:,2]));support_before=lowest+C@n-h
 for d,position,strength in [(FIT,result,1.),(OUT,C+alpha*(result-C),alpha)]:
  position=position.astype(C.dtype);proj=project(K,position,f,center);shift=np.linalg.norm(proj-Q,axis=-1);rows=[]
  for i in samples:
   mask=cv2.imread(str(SOURCE/'output/masks'/f'{i:08d}.png'),0);mask=cv2.resize(mask,(meta['width']//2,meta['height']//2),interpolation=cv2.INTER_NEAREST)>0;row=dict(frame=i)
   for name,c in [('before',C[i]),('after',position[i])]:
    points=V[i]+c;px=np.round((points[:,:2]/points[:,2:]*f+center)*.5).astype(np.int32);raster=np.zeros(mask.shape,np.uint8)
    for tri in px[faces]:cv2.fillConvexPoly(raster,tri,1)
    row[name]=float(np.logical_and(raster>0,mask).sum()/np.logical_or(raster>0,mask).sum())
   rows.append(row)
  depth=abs(np.diff(position[:,2]));support=lowest+position@n-h;change=np.linalg.norm(position-C,axis=-1)
  checks=dict(solver_converged=sol['success'],depth_step_below_005=bool(depth.max()<=.05),projection_p95=bool(np.percentile(shift,95)<=3),projection_max=bool(shift.max()<=10),silhouette_mean=bool(np.mean([r['after']-r['before'] for r in rows])>=-.01),silhouette_worst=bool(min(r['after']-r['before'] for r in rows)>=-.03),supported_phase_residual=bool(abs(support[w>0]).max()<=abs(support_before[w>0]).max()+.01),bounded_translation=bool(change.max()<=.35))
  metrics=dict(source_sha256=sha(SOURCE/'input.mp4'),solver=sol,alpha=strength,depth_step=dict(before=stats(before_depth),after=stats(depth)),root_step=dict(before=stats(np.linalg.norm(np.diff(C,axis=0),axis=1)),after=stats(np.linalg.norm(np.diff(position,axis=0),axis=1))),translation_change=stats(change),projection_shift_pixels=stats(shift),silhouette=dict(samples=rows,mean_before=float(np.mean([r['before'] for r in rows])),mean_after=float(np.mean([r['after'] for r in rows]))),supported_phase_residual=dict(before=stats(abs(support_before[w>0])),after=stats(abs(support[w>0]))),flight_lower_envelope=[dict(interval=iv,before_max=float(support_before[slice(*iv)].max()),after_max=float(support[slice(*iv)].max())) for iv in phases['clearly_airborne_intervals']],relative_depth_reduction=float(1-depth.max()/before_depth.max()),checks=checks,numeric_candidate_pass=all(checks.values()),limits=protocol['limits'])
  save(d/'metrics.json',metrics);save(d/'root-series.json',dict(before=C.tolist(),after=position.tolist()));stage(d,raw,position,proj)
  if d==OUT:save(d/'protocol.json',dict(protocol,alpha=alpha,unbounded_metrics_sha256=sha(FIT/'metrics.json'),method='Deterministic global feasible step using same 3px p95/10px max image bounds. No optimizer rerun.'))
  print(d.name+': '+json.dumps({k:v for k,v in metrics.items() if k not in ['silhouette','limits']}),flush=True)
if __name__=='__main__':main()
