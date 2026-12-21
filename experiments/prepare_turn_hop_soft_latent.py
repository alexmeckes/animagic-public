"""Freeze one soft latent-refinement trial, without altering saved evidence."""
from pathlib import Path
import hashlib,json,shutil,tarfile
import numpy as np
from turn_hop_pose_anchor_geometry import samples
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_soft_latent'
A=R/'experiments/out/dog_turn_hop_pose_anchor';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 P.mkdir(exist_ok=False);(P/'checkpoint').mkdir()
 for name in ['motion-latents.pt','anchor-native.npz']:shutil.copy2(A/'checkpoint'/name,P/'checkpoint'/name)
 shutil.copytree(A/'baseline',P/'baseline');shutil.copytree(A/'input',P/'input')
 for name,source in [('source.mp4',A/'source.mp4'),('baseline-independent',B/'independent')]:
  (P/name).symlink_to(source.resolve(),target_is_directory=source.is_dir())
 for name in ['aligned17.npz','alignment.json']:shutil.copy2(A/name,P/name)
 v=np.load(P/'baseline/deformations_vertices.npy');f=np.load(P/'baseline/deformations_faces.npy')
 rng=np.random.default_rng(449)
 # Uniform faces for strain; separate area-weighted barycentric surface samples.
 tri=v[0][f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=-1)/2
 geom_ids=rng.choice(np.flatnonzero(area>1e-10),1024,replace=False)
 surface_ids=rng.choice(len(f),1024,p=area/area.sum())
 uv=rng.random((1024,2));flip=uv.sum(1)>1;uv[flip]=1-uv[flip]
 weights=np.c_[1-uv.sum(1),uv]
 combined=np.concatenate([f[geom_ids],f[surface_ids]])
 ids,local=np.unique(combined,return_inverse=True);local=local.reshape(-1,3)
 native=v[:,:,[1,2,0]].copy();native[:,:,2]*=-1
 rest=native[0,ids][local[:1024]]
 lengths=np.stack([np.linalg.norm(rest[:,1]-rest[:,0],axis=-1),np.linalg.norm(rest[:,2]-rest[:,1],axis=-1),np.linalg.norm(rest[:,0]-rest[:,2],axis=-1)],axis=-1)
 areas=np.linalg.norm(np.cross(rest[:,1]-rest[:,0],rest[:,2]-rest[:,0]),axis=-1)/2
 clean=np.load(P/'aligned17.npz');target=samples(clean['vertices'],clean['faces'],count=2048,seed=450)
 target=target[:,[1,2,0]].copy();target[:,2]*=-1
 np.savez_compressed(P/'checkpoint/fit-samples.npz',query_ids=ids,geometry_faces=local[:1024],surface_faces=local[1024:],
  surface_weights=weights.astype('float32'),target=target.astype('float32'),rest_lengths=lengths.astype('float32'),rest_areas=areas.astype('float32'),
  baseline_native=native[:,ids].astype('float32'),anchor8_native=native[8].astype('float32'),anchor_faces=f)
 for name,source in [('worker.py','run_turn_hop_soft_latent_gpu.py'),('soft_latent_geometry.py','soft_latent_geometry.py')]:shutil.copy2(R/'experiments'/source,P/name)
 old=json.loads((A/'protocol.json').read_text())
 pr=dict(path='Novel-motion dog turning hop. Diagnostic mesh recovery; eventual rig remains SkinTokens.',
  hypothesis='Small existing-latent adjustments with soft frame17 surface guidance and decoded strain/collapse penalties may improve jump/landing without hard pose replacement.',
  intervention='Optimize only saved StageI latent frames16-19 in window8-23 through frozen StageII. No denoising rerun or model-weight updates. Full unchanged decoder then reads candidate sequence.',
  geometry_target='Previously aligned independent frame17; inferred shape/coordinate prior, not observed 3D truth.',
  sampling='Fixed1024 uniform triangles for geometry,1024 opening-area sampled barycentric surface points,2048 clean target samples. Full-mesh evaluation held out from loss sampling.',
  optimized_frames=[16,17,18,19],window=list(range(8,24)),target_frames=[16,17,18,19],steps=8,learning_rate=.01,relative_latent_rms_cap=.05,
  loss_weights=dict(surface=1.,stretch=.05,collapse=.05,fidelity=1.,latent=.01),
  height=float(np.ptp(v[0,:,2])),
  gates=dict(baseline_replay_max_abs=1e-5,subset_forward_max_abs=1e-5,finite_nonzero_gradient=True),
  evaluation='Inspect full31frames; clean17 excluded from recovery claims. Frames16,18,19 receive geometry priors; frames20-30 are untouched latent holdouts but decoder context may change. Check paws, action, transitions and independent shapes separately.',
  budget='One GPU session,8 optimizer updates,4 single-target decoder backward passes/update plus gradient preflight;2 full sequence decodes;4 changed spatial readouts.2400second worker cap, no parameter sweep.',
  upstream_hashes=old['upstream_hashes'],worker_sha256=sha(P/'worker.py'),
  frozen_inputs={str(p.relative_to(R)):sha(p) for p in [A/'checkpoint/motion-latents.pt',A/'baseline/deformations_vertices.npy',A/'aligned17.npz',A/'workflow-review.json',B/'workflow-review.json']})
 for rel in ['actionmesh/model/temporal_autoencoder.py','actionmesh/model/utils/block.py','actionmesh/model/utils/attention_processor.py']:
  pr['upstream_hashes'][rel]=sha(R/'experiments/out/actionmesh_upstream'/rel)
 pr['input_hashes']={str(p.relative_to(P)):sha(p) for folder in ['checkpoint','baseline','input'] for p in (P/folder).rglob('*') if p.is_file()}
 pr['input_hashes'].update({n:sha(P/n) for n in ['aligned17.npz','alignment.json','soft_latent_geometry.py']})
 (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
 with tarfile.open(P/'input.tar.gz','w:gz') as tar:
  for n in ['protocol.json','worker.py','soft_latent_geometry.py','checkpoint','baseline','input','aligned17.npz','alignment.json']:tar.add(P/n,arcname=n)
 print('Frozen soft latent trial:',len(ids),'query vertices,8 steps,5% per-frame latent RMS cap')
if __name__=='__main__':main()
