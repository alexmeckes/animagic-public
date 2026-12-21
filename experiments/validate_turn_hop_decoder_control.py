"""Execution/integrity checks; visual result is a separate required review."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_decoder_control'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 pr=json.loads((P/'protocol.json').read_text());run=json.loads((P/'run-record.json').read_text())
 assert run['status']=='completed_needs_visual_review'
 assert run['generation_calls']==run['optimizer_steps']==run['tracking_calls']==0
 assert len(run['outputs'])==10 and len(run['frozen_weights'])==3
 assert all(x['passed'] for x in run['replay'].values())
 for mode in ['standard16','standard32']:
  assert all(v=='TripoSGAttnProcessor2_0' for v in run['processors'][mode].values())
 assert 'FlashTripoSGAttnProcessor2_0' in run['processors']['flash16'].values()
 for field,root in [('frozen_inputs',R),('input_hashes',P)]:
  for n,h in pr[field].items():assert sha(root/n)==h,n
 manifest=json.loads((P/'manifest.json').read_text())
 for n,h in manifest.items():assert sha(P/n)==h,n
 for n in ['temporal','direct']:
  z=torch.load(P/f'input/{n}.pt',map_location='cpu',weights_only=True);assert z.shape==(1,2048,64) and torch.isfinite(z).all()
 for row in run['outputs']:
  assert sha(P/row['name'])==row['sha256'];a=np.load(P/row['name']);assert np.isfinite(a['vertices']).all() and a['faces'].min()>=0 and a['faces'].max()<len(a['vertices'])
 a=json.loads((P/'render-audit.json').read_text());assert len(a['screen_bound_fractions'])==3
 assert all(len(v)==12 and max(v.values())<1 for v in a['screen_bound_fractions'].values())
 cpu=json.loads((P/'cpu-extraction.json').read_text());assert len(cpu['rows'])==2
 for x in cpu['rows']:
  assert sha(P/f"fields/dense127-{x['pose']}.npy")==x['input_sha256']
  assert sha(P/f"meshes/uniform127-{x['pose']}.npz")==x['output_sha256']
 assert json.loads((P/'gpu-stop.json').read_text())['status']=='EXITED'
 result=dict(status='passed',meaning='Execution and artifact integrity only; does not approve anatomy, animation or delivery.',manifest_files=len(manifest),gpu_meshes=len(run['outputs']),cpu_meshes=2,auxiliary_limit='Raw dense DMC adds domain closure; exploratory CPU extraction changes meshing algorithm. No claim of isolated production-extraction equivalence.',generation_calls=0,optimizer_steps=0,tracking_calls=0)
 (P/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
