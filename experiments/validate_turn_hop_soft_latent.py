"""Integrity/controls for latent refinement; never infer visual acceptance."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
import torch
from PIL import Image
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_soft_latent';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def th(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def main():
 pr=json.loads((P/'protocol.json').read_text());record=json.loads((P/'run-record.json').read_text())
 assert record['status']=='completed_needs_visual_review' and record['weights_unchanged']
 assert len(record['optimizer_steps'])==pr['steps']==8
 assert len(record['stage2_decodes'])==2 and record['stage0_calls']==0 and not record['stage1_windows']
 for name in ['stage2-control.json','subset-control.json','gradient-control.json']:assert json.loads((P/name).read_text())['passed'],name
 for name,digest in pr['frozen_inputs'].items():assert sha(R/name)==digest,name
 for name,digest in pr['input_hashes'].items():assert sha(P/name)==digest,name
 manifest=json.loads((P/'manifest.json').read_text())
 for name,digest in manifest.items():assert sha(P/name)==digest,name
 assert json.loads((P/'gpu-stop.json').read_text())['status']=='EXITED'
 old=torch.load(P/'checkpoint/motion-latents.pt',map_location='cpu',weights_only=True)
 new=torch.load(P/'candidate-latents.pt',map_location='cpu',weights_only=True)
 assert new['timesteps']==old['timesteps'] and len(new['items'])==31
 relative={}
 for i,(a,b) in enumerate(zip(old['items'],new['items'],strict=True)):
  assert a.shape==b.shape and a.dtype==b.dtype and torch.isfinite(b).all()
  if i not in pr['optimized_frames']:assert th(a)==th(b),i
  else:
   relative[i]=float((a-b).square().mean().sqrt()/a.square().mean().sqrt())
   assert relative[i]<=pr['relative_latent_rms_cap']+1e-6
 baseline=np.load(P/'baseline/deformations_vertices.npy');v=np.load(P/'candidate/deformations_vertices.npy')
 baseline_review=json.loads((B/'workflow-review.json').read_text())
 assert v.shape==baseline.shape and np.isfinite(v).all() and np.array_equal(v[:16],baseline[:16])
 assert np.array_equal(np.load(P/'candidate/deformations_faces.npy'),np.load(P/'baseline/deformations_faces.npy'))
 for i in range(31):
  p=P/f'independent/{i:04d}.npz';a=np.load(p)
  assert np.isfinite(a['vertices']).all() and a['faces'].min()>=0 and a['faces'].max()<len(a['vertices'])
  if i not in pr['optimized_frames']:
   assert sha(p)==sha(B/f'independent/{i:04d}.npz')==baseline_review['artifact_hashes'][f'independent/{i:04d}.npz']
 audit=json.loads((P/'render-audit.json').read_text())
 assert all(max(bounds)<1 for methods in audit['candidate_screen_bound_fractions'].values() for bounds in methods.values())
 media=[]
 for method in ['independent','tracked']:
  for view in ['x','minus_x','quarter']:
   p=P/f'comparison-{method}-{view}.mp4'
   data=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=r_frame_rate,nb_read_frames','-of','json',str(p)]))['streams'][0]
   assert data['r_frame_rate']=='6/1' and data['nb_read_frames']=='31'
   with Image.open(p.with_suffix('.gif')) as im:assert im.n_frames==31
   media.append(p.name)
 result=dict(status='passed',meaning='Execution, frozen weights/inputs, trust region, artifact and media integrity only. No motion acceptance.',
  relative_latent_rms=relative,manifest_files=len(manifest),validated_videos=media,first16_meshes_exact=True,unchanged_latent_count=27)
 (P/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
