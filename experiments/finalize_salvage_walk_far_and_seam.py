"""Verify the combined candidate and bind stage-specific reviews to immutable evidence."""
import json,sys
from pathlib import Path
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from experiments.salvage_goofy_fall import dump,sha
from experiments.salvage_walk_crotch_fit import OUT,MOTION,CHAR

def main():
 r=load_rig(CHAR/'rig/rig_data.npz');patch=np.load(OUT/'weights.npz');motion=np.load(OUT/'candidate.npz');dom=r.weights.argmax(1);feet=np.flatnonzero(np.isin(dom,[3,4,7,8]));assert not patch['changed'][feet].any();assert sha(OUT/'candidate.npz')==sha(MOTION/'candidate.npz');assert (np.count_nonzero(patch['weights']>0,axis=1)<=4).all()
 dump(OUT/'combined-preservation.json',dict(foot_weights_exactly_unchanged=True,motion_exactly_unchanged_by_skin_repair=True,changed_vertices=int(patch['changed'].sum()),max_influences=4,foot_contact_audit=str(MOTION.relative_to(ROOT)/'validation.json'),roundtrip=str(OUT.relative_to(ROOT)/'roundtrip.json')))
 scripts=['salvage_walk_far_foot','audit_salvage_walk_far_foot','render_salvage_walk_far_foot','review_salvage_walk_far_foot','salvage_walk_crotch_bind','salvage_walk_crotch_fit','render_salvage_walk_crotch_fit','review_salvage_walk_crotch_fit','package_salvage_walk_crotch_closeup','audit_salvage_walk_crotch_roundtrip','finalize_salvage_walk_far_and_seam']
 for name in ['salvage_walk_far_foot','salvage_walk_crotch_bind','salvage_walk_crotch_fit']:
  folder=ROOT/'experiments/out'/name;protocol=json.loads((folder/'protocol.json').read_text());assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items());videos={}
  for path in folder.glob('*.mp4'):
   c=cv2.VideoCapture(str(path));fps=c.get(cv2.CAP_PROP_FPS);count=0
   while True:
    ok,_=c.read()
    if not ok:break
    count+=1
   c.release();assert count==64 and abs(fps-(6.4 if 'slow' in path.stem else 12.8))<1e-8;videos[path.name]=dict(frames=count,fps=fps,all_frames_decoded=True)
  dump(folder/'media-validation.json',videos)
  evidence=[p for p in folder.iterdir()if p.is_file()and p.suffix in ['.json','.npz','.png','.jpg','.mp4','.glb']and p.name not in ['workflow-review.json','review-hashes.json']]
  evidence+=[ROOT/'docs/reviews/salvage-walk-far-foot-and-seam.md',*[ROOT/f'experiments/{s}.py'for s in scripts]]
  dump(folder/'review-hashes.json',{str(p.relative_to(ROOT)):sha(p)for p in evidence});dump(folder/'workflow-review.json',dict(reviewer='Codex agent',date='2026-09-12',record='docs/reviews/salvage-walk-far-foot-and-seam.md',review_manifest_sha256=sha(folder/'review-hashes.json'),summary=dict(technical_status='passed',status='rejected'if name=='salvage_walk_crotch_bind'else'needs_review',export=False),scope='Current-walk candidate, not a general rig or approved engine animation.',visual='Source/before/after and alternate phase sheets, dense front sequence and seam closeup for final candidate; rejected heuristic judged by numeric regressions.',user_acceptance='not_given'))
 print('Frozen inputs, four-weight patch, unchanged boots, media and hash-bound reviews verified.')
if __name__=='__main__':main()
