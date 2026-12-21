"""Validate executed scope and preserved data independently of visual quality."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_predictor_adapter'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def th(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def main():
 pr=json.loads((P/'protocol.json').read_text());run=json.loads((P/'run-record.json').read_text());assert run['status']=='completed_needs_visual_review'
 for section,root in [('input_hashes',P),('frozen_inputs',R)]:
  for n,h in pr[section].items():assert sha(root/n)==h,n
 for n,h in json.loads((P/'manifest.json').read_text()).items():assert sha(P/n)==h,n
 assert run['stage2_calls']==0
 if 'resume' in pr:
  assert run['encoder_calls']==0 and run['reused_encoder_calls']==31
  a=R/pr['resume']['original_attempt'];original=json.loads((a/'run-record.json').read_text())
  assert original['encoder_calls']==31 and original['optimizer_steps']==0 and not original['preflight_numeric_passed']
  assert sha(P/'encoded-poses.pt')==sha(a/'encoded-poses.pt')==pr['resume']['reused_encoded_poses_sha256']
  assert json.loads((P/'analytic-grid-control.json').read_text())['passed']
  from actionmesh_grid_coordinates import correct_export
  for i in pr['preflight_frames']:
   raw=np.load(a/f'preflight/{i:04d}.npz');corrected=np.load(P/f'preflight/{i:04d}.npz')
   assert np.array_equal(raw['faces'],corrected['faces'])
   np.testing.assert_array_equal(correct_export(raw['vertices']),corrected['vertices'])
 else:assert run['encoder_calls']==31
 assert torch.load(P/'encoded-poses.pt',map_location='cpu',weights_only=True).shape==(31,1024,64)
 for row in run['outputs']:
  p=P/row['name'];assert sha(p)==row['sha256'];a=np.load(p);assert np.isfinite(a['vertices']).all() and a['faces'].min()>=0 and a['faces'].max()<len(a['vertices'])
 assert json.loads((P/'gpu-stop.json').read_text())['status']=='EXITED'
 audits=['preflight-render-audit.json']
 if run['training_ran']:
  assert run['preflight_numeric_passed'] and run['optimizer_steps']==64 and run['base_predictor_unchanged'] and run['spatial_decoder_unchanged']
  for n in ['zero-adapter-control.json','ai-replay-control.json']:assert json.loads((P/n).read_text())['passed']
  decision=json.loads((P/'training-decision.json').read_text());assert decision['run_training'] and decision['protocol_sha256']==sha(P/'protocol.json') and decision['user_acceptance'] is None
  for n,h in decision['reviewed_artifact_hashes'].items():assert sha(P/n)==h,n
  old=torch.load(P/'input/ai-latents.pt',map_location='cpu',weights_only=True);new=torch.load(P/'candidate-latents.pt',map_location='cpu',weights_only=True)
  assert old['timesteps']==new['timesteps']
  for i,(a,b) in enumerate(zip(old['items'],new['items'],strict=True)):
   assert a.shape==b.shape and a.dtype==b.dtype and torch.isfinite(b).all()
   if i not in pr['ai_new_frames']:assert th(a)==th(b)
  assert len(json.loads((P/'training-history.json').read_text()))==64
  assert len(run['stage1_windows'])==2 and len(run['outputs'])==13
  audits.append('render-audit.json')
 else:assert run['optimizer_steps']==0 and not run['stage1_windows'] and len(run['outputs'])==5
 for name in audits:
  a=json.loads((P/name).read_text());assert all(max(v.values())<1 for v in a['screen_bound_fractions'].values())
 r=dict(status='passed',meaning='Execution/artifact integrity only, not motion, skin or game delivery acceptance.',training_ran=run['training_ran'],optimizer_steps=run['optimizer_steps'],static_outputs=len(run['outputs']),stage2_calls=0)
 (P/'validation.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
