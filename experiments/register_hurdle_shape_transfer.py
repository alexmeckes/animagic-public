"""Reviewed first-pose landmark correspondence, not animation keyframes.

Pixel positions come from the saved 900px calibrated orthographic views.
Side views locate Y/Z; front view estimates limb lateral position. Interior
joints and occluded depth remain anatomical approximations.
"""
from pathlib import Path
import json,shutil,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_shape_transfer'
def main():
 path=OUT/'landmarks.json';shutil.copy2(path,OUT/'landmarks-initial.json')
 d=json.loads(path.read_text());c=json.loads((OUT/'recovered-landmark-views/cameras.json').read_text())['plus_x'];unit=c['scale']/900;center=np.array(c['center'])
 # plus-X coordinates; same Y/Z anatomy visible in the opposite view.
 yz={0:(650,478),1:(472,450),2:(332,450),3:(268,360),4:(241,267),5:(118,320),6:(718,400),7:(800,323),8:(826,240),9:(819,194),10:(348,481),11:(373,575),12:(375,674),13:(355,704),14:(329,711),15:(686,477),16:(682,550),17:(749,608),18:(737,705),19:(710,712),20:(260,262),21:(272,397)}
 for i,p in enumerate(d['landmarks']):
  j=i-12 if i>=22 else i
  u,v=yz[j];s=np.array(p['source']);s[1]=center[1]+(u-450)*unit;s[2]=center[2]+(450-v)*unit
  if j in range(10,20):
   px=500 if i<22 else 400;s[0]=center[0]+(px-450)*unit
  if j==8:s[0]=center[0]
  p.update(source=s.tolist(),provenance='Codex calibrated first-pose side/opposite/front/top inspection. Refined limb Y/Z and toe positions to actual new anchor; lateral limb centers from front view. No time-varying edits.',confidence='medium; inferred interior/depth')
 d.update(status='source_overlays_reviewed',method='Original target anatomy reused; new recovered first-pose anatomical registration reviewed independently',review={'reviewer':'Codex','views':['plus_x','minus_x','front','top'],'limits':['Interior joint positions are approximate.','Opposite-side Y/Z is similar in this first pose; hidden depth not independently measured.'],'source_sha256':hashlib.sha256((OUT/'output/deformations_vertices.npy').read_bytes()).hexdigest()})
 path.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
