"""Freeze the failed and clean jump latents before a bounded decoding control."""
from pathlib import Path
import hashlib,json,shutil,tarfile
import numpy as np
import torch
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_decoder_control'
B=R/'experiments/out/dog_turn_hop_stage1_overlap';D=R/'experiments/out/dog_turn_hop_direct_shapes';S=R/'experiments/out/dog_turn_hop_spatial_guidance'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 P.mkdir(exist_ok=False);(P/'input').mkdir()
 cp=S/'checkpoint/motion-latents.pt';z=torch.load(cp,map_location='cpu',weights_only=True)['items'][17][None]
 torch.save(z,P/'input/temporal.pt');shutil.copy2(D/'latents/0017.pt',P/'input/direct.pt')
 for pose,source in [('temporal',B),('direct',D)]:shutil.copy2(source/'independent/0017.npz',P/f'input/{pose}-baseline.npz')
 shutil.copy2(S/'input/0017.png',P/'input/source.png')
 rng=np.random.default_rng(729);q=rng.uniform(-1.005,1.005,(8192,3)).astype('float32');np.save(P/'input/probe.npy',q)
 shutil.copy2(R/'experiments/run_turn_hop_decoder_control_gpu.py',P/'worker.py')
 old=json.loads((D/'protocol.json').read_text())
 frozen=[cp,D/'latents/0017.pt',B/'independent/0017.npz',D/'independent/0017.npz',B/'workflow-review.json',D/'workflow-review.json',S/'workflow-review.json']
 pr=dict(path='Novel-motion dog turning hop, frame17 only; SkinTokens retained for delivery.',
 hypothesis='Precision, attention implementation or adaptive extraction may contribute to the fragmented temporal shape.',
 intervention='Two fixed latents; exact flash16 replay, default attention float16 and float32 at unchanged depth9; default float32 adaptive vs dense at matched 127^3 grid.',
 bounds=[-1.005]*3+[1.005]*3,frame=17,seed=729,
 controls='Both original float16 flash shapes must replay exactly. Freeze input bytes and weights per dtype; no TF32; save actual attention classes and source.',
 budget='One cached A100 session; ten static extractions (two replays, four precision/attention variants, four coarse extraction controls); 1800-second worker cap. No fitting, denoising, tracking or parameter sweep.',
 review='All triangles retained; fixed opposing/quarter views. Describe connected components, area and sampled full-surface displacement, field disagreements. A useful repair requires recognizable paws/body and action without clean-control regression; metrics alone cannot approve anatomy.',
 limits=['Single pose, two inferred shape latents, no ground truth or animation quality claim.','Coarse uniform extraction tests gross adaptive artifacts at 127^3 only; it cannot exclude fine-scale artifacts at the production 505^3 lattice.','Preserve upstream depth7 vertex mapping (indices/128); matched extraction comparisons share its global scale bias.','Precision comparison includes weight, latent and query rounding; no claim to isolate each separately.','No SkinTokens calls, rig fitting, engine export, training or workflow-default promotion.'],
 upstream_hashes=old['upstream_hashes'],worker_sha256=sha(P/'worker.py'),frozen_inputs={str(x.relative_to(R)):sha(x) for x in frozen},input_hashes={str(x.relative_to(P)):sha(x) for x in (P/'input').iterdir()})
 (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
 with tarfile.open(P/'input.tar.gz','w:gz') as t:
  for n in ['input','worker.py','protocol.json']:t.add(P/n,arcname=n)
 print('Prepared fixed-latent decoder control.')
if __name__=='__main__':main()
