"""Prepare numeric/two-view evidence as cases arrive; never approve transfer."""
from pathlib import Path
import time,sys,subprocess,json,hashlib
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/sam_body4d'
for action in ['run','jump','use']:
 case='human-suite-'+action;p=BASE/case
 while not (p/'retrieved.json').exists():
  if (BASE/'game-suite-session/gpu-stop.json').exists():raise RuntimeError('GPU stopped before '+case+' retrieval')
  time.sleep(10)
 if (p/'human-review-ready.json').exists():continue
 log=p/'local-review.log'
 with log.open('w') as f:
  subprocess.run([sys.executable,str(ROOT/'experiments/measure_human_fall_sam.py'),'--case',case],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
  subprocess.run(['/Applications/Blender.app/Contents/MacOS/Blender','-b','-t','6','--python',str(ROOT/'experiments/review_sam_body4d.py'),'--',case],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
  subprocess.run([sys.executable,str(ROOT/'experiments/compare_sam_body4d.py'),case],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
 raw={str(q.relative_to(p)):hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted((p/'output/raw/1').glob('*.npz'))};(p/'raw-manifest.json').write_text(json.dumps(raw,indent=2)+'\n');(p/'human-review-ready.json').write_text(json.dumps(dict(status='Ready for agent visual review; transfer not approved',source_sha256=hashlib.sha256((p/'input.mp4').read_bytes()).hexdigest()),indent=2)+'\n');print(case+': human review ready',flush=True)
