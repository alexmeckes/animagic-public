"""Validate execution, preserved baselines and delivery claims separately."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
import torch
from PIL import Image
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_spatial_guidance';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def th(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def main():
 pr=json.loads((P/'protocol.json').read_text());r=json.loads((P/'run-record.json').read_text())
 assert r['status']=='completed_needs_visual_review' and r['spatial_weights_unchanged'] and r['original_latents_unchanged']
 assert len(r['fit'])==4 and all(x['steps']==pr['steps']==24 for x in r['fit'])
 assert r['stage0_calls']==r['stage1_calls']==0
 assert json.loads((P/'spatial-control.json').read_text())['passed']
 assert all(x['passed'] for x in json.loads((P/'gradient-controls.json').read_text()).values())
 for section in ['frozen_inputs','input_hashes']:
  root=R if section=='frozen_inputs' else P
  for n,h in pr[section].items():assert sha(root/n)==h,n
 manifest=json.loads((P/'manifest.json').read_text())
 for n,h in manifest.items():assert sha(P/n)==h,n
 assert json.loads((P/'gpu-stop.json').read_text())['status']=='EXITED'
 original=torch.load(P/'checkpoint/motion-latents.pt',map_location='cpu',weights_only=True);candidate=torch.load(P/'candidate-latents.pt',map_location='cpu',weights_only=True)
 assert original['timesteps']==candidate['timesteps'] and len(candidate['items'])==31
 rms={};br=json.loads((B/'workflow-review.json').read_text())
 for i,(a,b) in enumerate(zip(original['items'],candidate['items'],strict=True)):
  assert a.shape==b.shape and a.dtype==b.dtype and torch.isfinite(b).all()
  p=P/f'independent/{i:04d}.npz';m=np.load(p);assert np.isfinite(m['vertices']).all() and m['faces'].min()>=0 and m['faces'].max()<len(m['vertices'])
  if i in pr['optimized_frames']:
   rms[i]=float((a-b).square().mean().sqrt()/a.square().mean().sqrt());assert rms[i]<=pr['relative_latent_rms_cap']+1e-6
  else:
   assert th(a)==th(b);assert sha(p)==br['artifact_hashes'][f'independent/{i:04d}.npz']
 decision=json.loads((P/'tracking-decision.json').read_text());assert decision['protocol_sha256']==sha(P/'protocol.json') and decision['user_acceptance'] is None
 for n,h in decision['reviewed_artifact_hashes'].items():assert sha(P/n)==h,n
 assert decision['run_tracking']==r['tracking_ran']
 audits=['shape-render-audit.json'];methods=['independent']
 if r['tracking_ran']:
  assert r['tracking_weights_unchanged'] and len(r['stage2_decodes'])==2
  assert json.loads((P/'stage2-control.json').read_text())['passed']
  v=np.load(P/'candidate/deformations_vertices.npy');base=np.load(P/'baseline/deformations_vertices.npy')
  assert v.shape==base.shape and np.isfinite(v).all() and np.array_equal(v[:16],base[:16])
  assert np.array_equal(np.load(P/'candidate/deformations_faces.npy'),np.load(P/'baseline/deformations_faces.npy'))
  methods.append('tracked');audits.append('render-audit.json')
 else:assert not r['stage2_decodes']
 for name in audits:
  a=json.loads((P/name).read_text());assert all(max(bounds)<1 for methods_a in a['candidate_screen_bound_fractions'].values() for bounds in methods_a.values())
 videos=[]
 for method in methods:
  for view in ['x','minus_x','quarter']:
   p=P/f'comparison-{method}-{view}.mp4';d=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=r_frame_rate,nb_read_frames','-of','json',str(p)]))['streams'][0]
   assert d['r_frame_rate']=='6/1' and d['nb_read_frames']=='31'
   with Image.open(p.with_suffix('.gif')) as im:assert im.n_frames==31
   videos.append(p.name)
 result=dict(status='passed',meaning='Integrity/execution only; not anatomy, motion or delivery acceptance.',relative_latent_rms=rms,tracking_ran=r['tracking_ran'],manifest_files=len(manifest),validated_videos=videos)
 (P/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
