"""Bind the reviewed contact-fit candidate to verified media and frozen inputs."""
from pathlib import Path
import json,sys
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_contact_fit import OUT,BASE
from experiments.salvage_goofy_fall import dump,sha

def main():
 protocol=json.loads((OUT/'protocol.json').read_text());assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items());base=np.load(BASE/'candidate.npz');saved=np.load(OUT/'baseline.npz');assert all(np.array_equal(base[k],saved[k])for k in base.files)
 videos={}
 for p in sorted(OUT.glob('*.mp4')):
  cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS);count=0
  while True:
   ok,_=cap.read()
   if not ok:break
   count+=1
  cap.release();assert count==64 and abs(fps-(6.4 if 'slow' in p.stem else 12.8))<1e-8;videos[p.name]=dict(frames=count,fps=fps,fully_decoded=True)
 checks=json.loads((OUT/'validation.json').read_text());checks.update(videos=videos,input_hashes_unchanged=True,baseline_arrays_exactly_preserved=True);dump(OUT/'validation.json',checks)
 files=[p for p in OUT.iterdir()if p.is_file()and p.suffix in ['.npz','.json','.mp4','.jpg','.png']and p.name not in ['review-hashes.json','workflow-review.json']]
 scripts=['salvage_walk_contact_fit','observe_salvage_walk_toes','render_salvage_walk_contact_fit','review_salvage_walk_contact_fit','audit_salvage_walk_contact_fit','package_salvage_walk_contact_closeup','finalize_salvage_walk_contact_fit']
 files += [ROOT/'docs/reviews/salvage-walk-contact-fit.md',*[ROOT/f'experiments/{s}.py'for s in scripts]]
 dump(OUT/'review-hashes.json',{str(p.relative_to(ROOT)):sha(p)for p in files});dump(OUT/'workflow-review.json',dict(reviewer='Codex agent',date='2026-09-12',record='docs/reviews/salvage-walk-contact-fit.md',review_manifest_sha256=sha(OUT/'review-hashes.json'),summary=dict(technical_status='passed',status='needs_review',export=False),decision='Retain contact improvement; do not approve whole animation or promote defaults.',regressions=['Far toe source-image error','Maximum crotch seam stretch','Small L boot strain increase'],visual_scope='Two-view source/before/after phase sheets and dense foot sequence; no continuous realtime playback claim.',user_feedback='Prior arms preferred, prior feet rejected; this candidate not yet reviewed by user.'))
 print('All six videos decoded; inputs and baseline verified; review bound to candidate hashes.')
if __name__=='__main__':main()
