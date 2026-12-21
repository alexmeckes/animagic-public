"""Finalize immutable arm comparison and explicitly rejected shoulder trials."""
from pathlib import Path
import sys,json,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_goofy_fall import dump,sha

def main():
 names=['salvage_walk_reattach_arms','salvage_walk_shoulder_bind','salvage_walk_shoulder_fit','salvage_walk_shoulder_supports'];out=ROOT/'experiments/out'/names[0];media={}
 for p in out.glob('*.mp4'):
  cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS);n=0
  while True:
   ok,im=cap.read()
   if not ok:break
   n+=1
  cap.release();assert n==64 and abs(fps-(6.4 if '-slow' in p.stem else 12.8))<1e-6;media[p.name]=dict(frames=n,fps=fps,seconds=n/fps,sha256=sha(p))
 assert len(media)==4;dump(out/'media-validation.json',media)
 for name in names:
  p=ROOT/'experiments/out'/name;proto=json.loads((p/'protocol.json').read_text())
  for path,h in proto['hashes'].items():assert sha(ROOT/path)==h,path
  if name!=names[0]:assert sha(p/'candidate.npz')==sha(out/'candidate.npz')
  else:assert sha(p/'baseline.npz')==sha(ROOT/'experiments/out/salvage_walk_posture_fit/candidate.npz')
  rejected=name!=names[0];dump(p/'summary.json',dict(technical_status='measured',status='rejected' if rejected else 'needs_review',export=False,reviewer='Codex agent',user_acceptance=False,reason='Skin changes trade reduced compression for worse stretch and/or challenge-pose regressions; use previous rig.' if rejected else 'Retain improved source hand alignment with fixed posture and feet; shoulder deformation remains unqualified.',review='docs/reviews/salvage-walk-arms-and-shoulders.md'))
  files=[x for x in p.iterdir()if x.is_file()and x.name!='review-hashes.json'];files += [ROOT/'experiments'/f'{name}.py',ROOT/'experiments/audit_salvage_walk_arms_shoulders.py',Path(__file__),ROOT/'docs/reviews/salvage-walk-arms-and-shoulders.md',ROOT/'experiments/salvage_walk_posture_fit.py',ROOT/'experiments/salvage_landmark_fall.py',ROOT/'animagic/stages/ik.py']
  if not rejected:files += [ROOT/'experiments/render_salvage_walk_reattach_arms.py',ROOT/'experiments/review_salvage_walk_reattach_arms.py']
  dump(p/'review-hashes.json',{str(x.relative_to(ROOT)):sha(x)for x in files})
 print('Verified four media, frozen input hashes and exact motion preservation. One review motion candidate; three rejected skin trials.')
if __name__=='__main__':main()
