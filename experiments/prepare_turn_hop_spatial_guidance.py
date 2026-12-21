"""Freeze aligned shape priors and implicit-field samples before GPU fitting."""
from pathlib import Path
import hashlib,json,shutil,tarfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from turn_hop_pose_anchor_geometry import samples,align
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_spatial_guidance'
A=R/'experiments/out/dog_turn_hop_pose_anchor';B=R/'experiments/out/dog_turn_hop_stage1_overlap';D=R/'experiments/out/dog_turn_hop_direct_shapes'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def native(x):
 y=x[:,[1,2,0]].copy();y[:,2]*=-1;return y

def main():
 P.mkdir(exist_ok=False)
 for folder in ['checkpoint','targets','teacher-latents','independent']:(P/folder).mkdir()
 for n in ['motion-latents.pt','anchor-native.npz']:shutil.copy2(A/'checkpoint'/n,P/'checkpoint'/n)
 shutil.copy2(B/'independent/0017.npz',P/'checkpoint/baseline17.npz')
 shutil.copytree(A/'baseline',P/'baseline');shutil.copytree(A/'input',P/'input')
 (P/'source.mp4').symlink_to((A/'source.mp4').resolve())
 for i in range(31):
  if i not in [16,17,18,19]:(P/f'independent/{i:04d}.npz').symlink_to(B/f'independent/{i:04d}.npz')
 height=float(np.ptp(np.load(P/'baseline/deformations_vertices.npy')[0,:,2]))
 frames=[16,17,18,19];alignments={};frozen=[A/'checkpoint/motion-latents.pt',A/'baseline/deformations_vertices.npy',B/'workflow-review.json',D/'workflow-review.json',R/'experiments/out/dog_turn_hop_soft_latent/workflow-review.json']
 for i in frames:
  source=np.load(D/f'independent/{i:04d}.npz');old=np.load(B/f'independent/{i:04d}.npz')
  if i==17:
   a=json.loads((A/'alignment.json').read_text());matrix=np.asarray(a['row_vector_matrix']);shift=np.asarray(a['translation']);scale=a['scale'];rotation=matrix/scale
   frozen.extend([A/'alignment.json',A/'aligned17.npz'])
  else:matrix,shift,scale,rotation=align(samples(source['vertices'],source['faces']),samples(old['vertices'],old['faces']))
  assert .5<scale<2 and np.rad2deg(Rotation.from_matrix(rotation).magnitude())<45,'Large inferred alignment: stop for review'
  used,inv=np.unique(source['faces'],return_inverse=True);faces=inv.reshape(source['faces'].shape)
  vertices=(source['vertices'][used]@matrix+shift).astype('float32')
  assert abs(native(vertices)).max()<1.005,'Aligned prior outside decoder domain'
  np.savez_compressed(P/f'targets/{i:04d}.npz',vertices=vertices,faces=faces)
  srcpoints=samples(vertices,faces,seed=443);oldpoints=samples(old['vertices'],old['faces'],seed=444)
  initial_error=max(np.percentile(cKDTree(srcpoints).query(oldpoints,workers=4)[0],95),np.percentile(cKDTree(oldpoints).query(srcpoints,workers=4)[0],95))/height
  alignments[i]=dict(row_vector_matrix=matrix.tolist(),translation=shift.tolist(),scale=scale,angle_degrees=float(np.rad2deg(Rotation.from_matrix(rotation).magnitude())),initial_surface_p95_over_height=float(initial_error),status='Inferred opening-coordinate prior fitted to imperfect temporal pose; not camera/world truth.')
  def queries(seed):
   rng=np.random.default_rng(seed)
   surface=samples(vertices,faces,count=4608,seed=seed)
   surface[512:]+=rng.normal(size=(4096,3))*height*rng.choice([.005,.015,.04],size=(4096,1))
   temporal=samples(old['vertices'],old['faces'],count=2048,seed=seed+1)+rng.normal(size=(2048,3))*.015*height
   lo=np.minimum(vertices.min(0),oldpoints.min(0))-.05*height;hi=np.maximum(vertices.max(0),oldpoints.max(0))+.05*height
   uniform=rng.uniform(lo,hi,(2048,3));q=np.concatenate([surface,temporal,uniform])
   teacher=(q-shift)@np.linalg.inv(matrix)
   q,t=native(q),native(teacher)
   valid=(abs(q).max(1)<1.005)&(abs(t).max(1)<1.005)
   assert valid.sum()>6000
   return q[valid].astype('float32'),t[valid].astype('float32')
  q,t=queries(520+i);hq,ht=queries(620+i)
  np.savez_compressed(P/f'checkpoint/queries-{i:04d}.npz',student=q,teacher=t,heldout_student=hq,heldout_teacher=ht)
  shutil.copy2(D/f'latents/{i:04d}.pt',P/f'teacher-latents/{i:04d}.pt')
  frozen.extend([D/f'independent/{i:04d}.npz',D/f'latents/{i:04d}.pt',B/f'independent/{i:04d}.npz'])
 (P/'alignments.json').write_text(json.dumps(alignments,indent=2)+'\n')
 for name,source in [('worker.py','run_turn_hop_spatial_guidance_gpu.py'),('spatial_field_guidance.py','spatial_field_guidance.py')]:shutil.copy2(R/'experiments'/source,P/name)
 old=json.loads((R/'experiments/out/dog_turn_hop_soft_latent/protocol.json').read_text())
 pr=dict(path='Novel dog-hop video reconstruction; SkinTokens retained as final rig.',hypothesis='Direct implicit-shape supervision of existing StageI latents may repair per-frame shapes better than penalties through StageII tracking.',
  intervention='Fit original overlap latents16-19 through frozen spatial VAE against aligned direct single-frame teacher fields. No teacher latent insertion, StageI rerun, StageII fitting or weight training.',
  optimized_frames=frames,steps=24,learning_rate=.01,relative_latent_rms_cap=.1,latent_prior_weight=.01,height=height,
  loss='Mean Bernoulli KL between implicit-field logits at fixed surface/near-surface/baseline/uniform points, plus normalized latent delta squared. This is field agreement, not physical signed distance.',
  controls='Exact baseline17 spatial extraction; cached versus uncached query agreement; finite nonzero latent gradient; frozen weights. Exact full baseline StageII replay if tracking approved.',
  tracking_gate='Agent inspect all four shapes under opposing and quarter views. Accept only for diagnostic if all full-surface distances improve, components do not lose more than1percentage point area, and no visible major regression. Preserve decision with hashes. Otherwise skip StageII.',
  budget='One GPU session,4x24 spatial optimizer steps,4 candidate readouts plus1 baseline replay; at most2 full StageII decodes after shape review.2400second worker cap;360second review wait; no sweep.',
  limits=['Full teacher surfaces include inferred hidden anatomy. No calibrated camera/world yaw or true animal3D pose.','Separate scale/rotation fits inherit StageI errors; four-target changes and new objective form one bundle.','All four optimized poses have shape targets; no claim of unsupplied shape recovery. Outside frames remain unchanged; tracking can still change them through context.','No original-rig fitting, contact or engine qualification.'],
  upstream_hashes=old['upstream_hashes'],worker_sha256=sha(P/'worker.py'),frozen_inputs={str(p.relative_to(R)):sha(p) for p in frozen})
 pr['input_hashes']={str(p.relative_to(P)):sha(p) for folder in ['checkpoint','teacher-latents','targets','baseline','input'] for p in (P/folder).rglob('*') if p.is_file()}
 pr['input_hashes'].update({n:sha(P/n) for n in ['alignments.json','spatial_field_guidance.py']})
 (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
 with tarfile.open(P/'input.tar.gz','w:gz') as tar:
  for n in ['protocol.json','worker.py','spatial_field_guidance.py','alignments.json','checkpoint','teacher-latents','targets','baseline','input']:tar.add(P/n,arcname=n)
 print(json.dumps(alignments,indent=2))
if __name__=='__main__':main()
