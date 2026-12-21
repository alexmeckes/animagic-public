"""Measure decoder controls without interpreting agreement as anatomy."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from measure_turn_hop_pose_anchor import describe
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_decoder_control'
def difference(x,y,h):
 d=np.concatenate([cKDTree(x).query(y,workers=4)[0],cKDTree(y).query(x,workers=4)[0]])/h
 return dict(p95_over_height=float(np.percentile(d,95)),rms_over_height=float(np.sqrt(np.mean(d*d))))
def main():
 rows={};fields={};coarse={}
 for pose in ['temporal','direct']:
  a=np.load(P/f'meshes/flash16-{pose}.npz');_,reference=describe(a['vertices'],a['faces']);h=float(np.ptp(a['vertices'][np.unique(a['faces'])],axis=0)[2])
  rows[pose]={};samples={}
  for mode in ['flash16','standard16','standard32','adaptive127','dense127','uniform127']:
   a=np.load(P/f'meshes/{mode}-{pose}.npz');stats,pts=describe(a['vertices'],a['faces']);samples[mode]=pts
   rows[pose][mode]=dict(**stats,vs_original=difference(reference,pts,h))
  coarse[pose]=dict(raw_dmc=difference(samples['adaptive127'],samples['dense127'],h),exploratory_marching_cubes=difference(samples['adaptive127'],samples['uniform127'],h))
  fields[pose]={}
  for first,last in [('flash16','standard16'),('standard16','standard32')]:
   x=np.load(P/f'fields/{first}-{pose}.npy');y=np.load(P/f'fields/{last}-{pose}.npy');d=abs(x-y)
   fields[pose][first+'_vs_'+last]=dict(max_abs=float(d.max()),mean_abs=float(d.mean()),sign_disagreement=float(np.mean((x>0)!=(y>0))))
 r=dict(shapes=rows,fields=fields,coarse_adaptive_vs_dense=coarse,limits='Sampled same-latent discrepancies, not truth error. Coarse extraction comparisons do not establish production-resolution equivalence. Height normalized separately for each original pose.')
 (P/'measurements.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
