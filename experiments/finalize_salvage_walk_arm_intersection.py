"""Save rejected-candidate decisions and bind completed collision evidence."""
from pathlib import Path
import json,hashlib,cv2
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
names=['salvage_walk_arm_intersection','salvage_walk_arm_surface_clearance','salvage_walk_full_body_clearance','salvage_walk_distal_clearance'];report=ROOT/'docs/reviews/salvage-walk-arm-intersection.md'
for name in names:
 p=ROOT/'experiments/out'/name
 for path,h in json.loads((p/'protocol.json').read_text())['hashes'].items():assert sha(ROOT/path)==h,path
 assert sha(p/'baseline.npz')==sha(ROOT/'experiments/out/salvage_walk_reattach_arms/candidate.npz')
 if name=='salvage_walk_full_body_clearance':
  media={}
  for f in p.glob('*.mp4'):
   cap=cv2.VideoCapture(str(f));fps=cap.get(cv2.CAP_PROP_FPS);n=0
   while True:
    ok,im=cap.read()
    if not ok:break
    n+=1
   cap.release();assert n==64 and abs(fps-(6.4 if '-slow' in f.stem else 12.8))<1e-6;media[f.name]=dict(frames=n,fps=fps,sha256=sha(f))
  assert len(media)==4;(p/'media-validation.json').write_text(json.dumps(media,indent=2)+'\n')
 (p/'summary.json').write_text(json.dumps(dict(technical_status='evaluated',status='rejected',export=False,reviewer='Codex agent',user_acceptance=False,reason='Outward correction or full-body clearance sacrifices source motion and/or retains actual crossings. No replacement promoted.',review=str(report.relative_to(ROOT))),indent=2)+'\n')
 files=[x for x in p.iterdir()if x.is_file()and x.name!='review-hashes.json']+[report,Path(__file__),ROOT/'experiments'/f'{name}.py',ROOT/'experiments/diagnose_salvage_walk_arm_intersection.py',ROOT/'experiments/check_salvage_walk_body_triangles.py',ROOT/'experiments/audit_salvage_walk_body_clearance.py']
 if name=='salvage_walk_full_body_clearance':files += [ROOT/'experiments/render_salvage_walk_full_body_clearance.py',ROOT/'experiments/review_salvage_walk_full_body_clearance.py']
 (p/'review-hashes.json').write_text(json.dumps({str(f.relative_to(ROOT)):sha(f)for f in files},indent=2)+'\n')
print('Frozen input hashes verified; all four trials explicitly rejected; collision evidence retained.')
