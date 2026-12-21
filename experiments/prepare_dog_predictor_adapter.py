"""Paired known-motion points with stable material identities across all poses."""
from pathlib import Path
import hashlib,json,shutil,tarfile
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_predictor_adapter'
K=R/'experiments/out/dog_camera_angle';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def native(v):
    y=v[..., [1,2,0]].copy();y[...,2]*=-1;return y
def main():
 P.mkdir(exist_ok=False);(P/'input').mkdir();(P/'input/ai').mkdir()
 a=np.load(K/'truth.npz');v=a['vertices'];f=a['faces']
 lo,hi=v.min((0,1)),v.max((0,1));center=(lo+hi)/2;scale=1.8/max(hi-lo)
 normalized=(v-center)*scale;nv=native(normalized);nf=f[:,::-1].copy()
 tri=nv[0,nf];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
 rng=np.random.default_rng(381);ids=rng.choice(len(f),32768,p=area/area.sum());uv=rng.random((32768,2));uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1]
 bary=np.c_[1-uv.sum(1),uv]
 features=[]
 for pose in nv:
  tri=pose[nf[ids]];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);length=np.linalg.norm(cross,axis=1)
  assert length.min()>1e-10
  features.append(np.c_[np.einsum('ni,nij->nj',bary,tri),cross/length[:,None]])
 features=np.asarray(features,dtype='float32');assert abs(features[:,:,:3]).max()<1.005
 subset=np.random.default_rng(44).choice(32768,4096,replace=False);pts=features[0,subset,:3].astype(float);dist=np.full(4096,np.inf);chosen=[];current=0
 for _ in range(1024):
  chosen.append(current);dist=np.minimum(dist,((pts-pts[current])**2).sum(1));current=int(np.argmax(dist))
 indices=subset[chosen];assert len(set(indices))==1024
 np.savez_compressed(P/'input/paired-points.npz',features=features,query_indices=indices,face_ids=ids,barycentric=bary,native_faces=nf)
 np.savez_compressed(P/'input/truth.npz',vertices=normalized.astype('float32'),faces=f,center=center,scale=scale)
 for name in ['side','quarter']:shutil.copytree(K/name/'processed',P/'input'/name)
 shutil.copytree(B/'conditioned',P/'input/ai',dirs_exist_ok=True)
 shutil.copy2(B/'candidate-latents.pt',P/'input/ai-latents.pt')
 for n in ['temporal_predictor_adapter.py','turn_hop_pose_anchor_geometry.py']:shutil.copy2(R/'experiments'/n,P/n)
 shutil.copy2(R/'experiments/run_dog_predictor_adapter_gpu.py',P/'worker.py')
 upstream=json.loads((R/'experiments/out/dog_turn_hop_spatial_guidance/protocol.json').read_text())['upstream_hashes']
 root=R/'experiments/out/actionmesh_upstream'
 for name in ['model/temporal_denoiser.py','model/utils/block.py','model/utils/attention_processor.py','scheduler/scheduler.py']:
  upstream['actionmesh/'+name]=sha(root/'actionmesh'/name)
 frozen=[K/'truth.npz',K/'workflow-review.json',B/'candidate-latents.pt',B/'workflow-review.json',R/'experiments/out/dog_turn_hop_decoder_control/workflow-review.json']
 pr=dict(path='Novel AI dog-hop reconstruction with unchanged final SkinTokens rig.',
 hypothesis='A small StageI weight adapter trained on corresponding known animal poses may improve temporal shape prediction on the existing AI hop.',
 training=dict(steps=64,learning_rate=1e-4,rank=8,seed=381,token_count=1024,windows=[list(range(16)),list(range(15,31))],scope='q/v low-rank adapters in self/image attention of last two blocks plus output projection. All original weights and both decoders frozen.',loss='Masked additive flow matching: x_sigma=(1-sigma)*z+sigma*noise, target z-noise; first 1-3 known poses, 1/8 image-dropout steps. Random sigma .05-.95.',data='Side-view known rendered turning jump only. Fixed canonical face IDs/barycentrics, normals updated per pose, fixed query identities. No AI targets in training.'),
 holdout='Quarter camera of same motion for loss only (view holdout, not new motion). Existing AI video is an unlabelled domain test, not quantitative ground truth.',
 normalization=dict(center=center.tolist(),scale=scale,native_transform='export [x,y,z] to [y,z,-x], reverse faces for outward native normals'),
 preflight_frames=[0,14,17,19,30],height=float(np.ptp(normalized[0,:,2])),roundtrip_limits=dict(p95_over_height=.025,p99_over_height=.05,max_octant_p95_over_height=.04,min_largest_component_area_fraction=.995),
 preflight_gate='All five encoded shapes must pass fixed surface/component gates and agent visual review before training. No relaxation or alternate encoding sweep.',
 ai_frames=list(range(8,24)),ai_new_frames=list(range(16,24)),ai_context_sha256=json.loads((B/'run-record.json').read_text())['context_sha256'],
 controls='Frozen data/source and base weights, exact zero-adapter prediction, finite nonzero adapter gradients, unchanged AI context, baseline AI-window replay <=1e-5. No training of decoder or SkinTokens.',
 budget='One 2700-second GPU worker; 31 encodes and five preflight readouts, at most64 training steps,16 fixed held-out loss evaluations, baseline+candidate AI window,8 candidate shape readouts. Review wait up to360sec; no sweep. Stop and retrieve on failure.',
 limits=['Known mesh motion inherits saved skeletal fit limitations; it is paired geometric supervision, not proven anatomical truth.','32,768 surface points and deterministic CPU FPS differ from original large training recipe.','Only one character and motion; quarter view reuses its geometry. Generalization unproven.','No StageII tracking, rig fitting, contacts, full-clip motion, engine or game export claim.'],
 upstream_hashes=upstream,worker_sha256=sha(P/'worker.py'),frozen_inputs={str(x.relative_to(R)):sha(x) for x in frozen})
 pr['input_hashes']={str(x.relative_to(P)):sha(x) for x in (P/'input').rglob('*') if x.is_file()}
 pr['input_hashes'].update({n:sha(P/n) for n in ['temporal_predictor_adapter.py','turn_hop_pose_anchor_geometry.py']})
 (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
 with tarfile.open(P/'input.tar.gz','w:gz') as t:
  for n in ['input','protocol.json','worker.py','temporal_predictor_adapter.py','turn_hop_pose_anchor_geometry.py']:t.add(P/n,arcname=n)
 print('Prepared paired canonical points, view holdout and frozen AI-hop test.')
if __name__=='__main__':main()
