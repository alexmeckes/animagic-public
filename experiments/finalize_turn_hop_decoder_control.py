"""Seal reviewed decoder-control evidence; never promote it to an animation."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_decoder_control'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 assert json.loads((P/'validation.json').read_text())['status']=='passed'
 visual=json.loads((P/'visual-review.json').read_text());assert visual['user_acceptance'] is None
 assert visual['status'] in ['rejected','needs_review','accepted_for_further_diagnosis']
 for n,h in visual['reviewed_artifact_hashes'].items():assert sha(P/n)==h,n
 stop=json.loads((P/'gpu-stop.json').read_text());assert stop['status']=='EXITED'
 run=json.loads((P/'run-record.json').read_text())
 files=[p for p in P.rglob('*') if p.is_file() and p.name!='workflow-review.json']
 scripts=list((R/'experiments').glob('*turn_hop_decoder_control*.py'))
 r=dict(summary=dict(technical_status='passed',status=visual['status'],export=False),reviewer='Codex agent',user_acceptance=None,baseline_rejection_preserved=True,default_promotion=False,
  representation='Ten independent shape extractions of two saved frame17 latents. No animation or rig fit; SkinTokens remains final delivery rig.',
  services=dict(generation_calls=0,optimizer_steps=0,tracking_calls=0,skin_predictions=0,rig_fits=0,weight_training=False,gpu_stop=stop,prior_startup=json.loads((P/'startup-attempt1/gpu-stop.json').read_text()),first_worker_gpu_stop=json.loads((P/'first-worker-gpu-stop.json').read_text())),
  visual_review=visual,artifact_hashes={str(p.relative_to(P)):sha(p) for p in files},implementation_hashes={str(p.relative_to(R)):sha(p) for p in scripts})
 (P/'workflow-review.json').write_text(json.dumps(r,indent=2)+'\n')
 assert all(sha(P/n)==h for n,h in r['artifact_hashes'].items())
 print('Sealed',len(files),'artifacts; no export or default promotion.')
if __name__=='__main__':main()
