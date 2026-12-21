"""Source silhouette travel versus raw/dense/rig travel, descriptive not calibrated truth."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_endframe'
def main():
 boxes=[]
 for p in sorted((BASE/'input').glob('*.png')):
  a=np.array(Image.open(p))[:,:,3]>127;y,x=np.where(a);boxes.append([x.min(),y.min(),x.max(),y.max()])
 b=np.array(boxes);centers=(b[:,:2]+b[:,2:])/2;H=float(np.median(b[:,3]-b[:,1]));out=dict(source=dict(bbox_centers_px=centers.tolist(),height_px_median=H,first_last_center_delta_over_height=((centers[-1]-centers[0])/H).tolist(),final_second_center_range_over_height=(np.ptp(centers[24:],axis=0)/H).tolist()),scope='Image silhouette centers and mesh mean centers are descriptors, not recovered root joints or calibrated3D contact. Shape changes can affect these centers.',stages={})
 for name,p,key in [('raw',BASE/'output/deformations_vertices.npy',None),('dense',BASE/'dense/candidate.npz','vertices'),('rig',BASE/'skeletal/fit/evaluated.npz','vertices')]:
  if not p.exists():continue
  data=np.load(p);v=data if key is None else data[key];c=v.mean(1);height=float(np.ptp(v[0,:,2]));out['stages'][name]=dict(first_last_center_delta_over_height=((c[-1]-c[0])/height).tolist(),center_range_over_height=(np.ptp(c,axis=0)/height).tolist(),final_second_center_range_over_height=(np.ptp(c[24:],axis=0)/height).tolist(),source_hash=hashlib.sha256(p.read_bytes()).hexdigest())
 (BASE/'trajectory-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
