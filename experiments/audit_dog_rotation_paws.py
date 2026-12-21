"""Post-review diagnostic: shape stability must not hide suppressed limb motion."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from measure_dog_rotation_control import rigid
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_rotation_control'

def main():
 rest=np.load(OUT/'truth.npz')['rest'];H=np.ptp(rest[:,2]);anchor=np.load(OUT/'articulation/aligned-recovery.npz')['vertices'][0]
 _,index=cKDTree(rest).query(anchor);mapped=rest[index];torso=(mapped[:,2]>.23)&(mapped[:,2]<.37)&(mapped[:,1]>-.13)&(mapped[:,1]<.23)
 report={}
 for name in ['articulation','combined']:
  v=np.load(OUT/name/'aligned-recovery.npz')['vertices'];truth=np.load(OUT/name/'truth.npz');Q=truth['root_rotation'];pivot=truth['pivot']
  target=np.einsum('fji,fvj->fvi',Q,truth['vertices']-pivot)+pivot
  neutral=[]
  for p in v:
   R,t=rigid(anchor[torso],p[torso]);neutral.append((p-t)@R)
  neutral=np.array(neutral);regions={}
  for side,sign in [('left',1),('right',-1)]:
   for limb,ysign in [('front',-1),('hind',1)]:
    choose=lambda x:(x[:,0]*sign>.025)&(x[:,1]*ysign>.06)&(x[:,2]<.035)
    a=choose(rest);b=choose(mapped);assert min(a.sum(),b.sum())>10
    td=target[:,a].mean(1)-target[0,a].mean(0);rd=neutral[:,b].mean(1)-neutral[0,b].mean(0)
    peak=int(np.argmax(np.linalg.norm(td,axis=1)));amplitude=float(np.max(np.linalg.norm(td,axis=1)));recovered=float(np.max(np.linalg.norm(rd,axis=1)))
    regions[limb+'_'+side]=dict(truth_vertices=int(a.sum()),recovery_vertices=int(b.sum()),truth_peak_frame=peak,truth_peak_displacement_over_height=amplitude/H,recovery_peak_displacement_over_height=recovered/H,peak_amplitude_ratio=recovered/amplitude,displacement_error_at_truth_peak_over_height=float(np.linalg.norm(rd[peak]-td[peak])/H))
  report[name]=regions
 (OUT/'paw-motion-diagnostic.json').write_text(json.dumps(dict(status='descriptive_post_visual_review',method='Opening nearest-neighbor assignment of low four-paw patches; true root yaw removed from truth and best torso rigid motion removed from recovery; compare displacement from each opening patch center.',limits='Approximate generated mesh correspondence; not anatomical contact or full joint fidelity. Peak amplitudes may occur at different times; endpoint metric alone cannot qualify motion.',cases=report),indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
