"""Decoder-only replay: keep later overlap meshes before selecting the next anchor."""
from pathlib import Path
import json,time,hashlib,traceback
CASE=Path('/tmp/animagic_dog_hurdle_reanchor');ROOT=Path('/workspace/animagic_actionmesh')
record=dict(status='importing',started=time.time(),stage1_calls=0,anchor_generations=0)
def save(): (CASE/'run-record.json').write_text(json.dumps(record,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (CASE/'run-record.json').exists();save()
try:
 import numpy as np
 import torch,trimesh
 from actionmesh.pipeline import ActionMeshPipeline
 from actionmesh.model.utils.storage import LatentBank,MeshBank
 from actionmesh.io.mesh_io import save_deformation
 from omegaconf import OmegaConf
 def th(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
 protocol=json.loads((CASE/'protocol.json').read_text())
 assert sha(ROOT/'source/actionmesh/pipeline.py')==protocol['pipeline_sha256']
 for n,h in protocol['checkpoint_hashes'].items():assert sha(CASE/'checkpoint'/n)==h
 record.update(status='loading_decoder',imports_seconds=time.time()-record['started'],gpu=torch.cuda.get_device_name(0));save()
 pipeline=ActionMeshPipeline(config_name='actionmesh.yaml',config_dir=str(ROOT/'source/actionmesh/configs'),dtype=torch.bfloat16,lazy_loading=True).to('cuda')
 pipeline._load_temporal_vae()
 assert all(getattr(pipeline,n) is None for n in ['image_to_3d_pipe','temporal_3D_denoiser','image_encoder','background_removal'])
 pipeline.cfg.sliding_window_autoencoder=8
 (CASE/'resolved-config.yaml').write_text(OmegaConf.to_yaml(pipeline.cfg,resolve=True))
 cp=torch.load(CASE/'checkpoint/motion-latents.pt',map_location='cpu',weights_only=True)
 lb=LatentBank(items=[t.to('cuda') for t in cp['items']],timesteps=cp['timesteps'],empty_dims=tuple(cp['empty_dims']))
 assert len(lb.items)==31
 hashes=[th(t) for t in lb.items];assert hashes==protocol['latent_item_hashes']
 a=np.load(CASE/'checkpoint/anchor-native.npz');anchor=trimesh.Trimesh(vertices=a['vertices'],faces=a['faces'],process=False)
 class ReplacingBank(MeshBank):
  capture=False
  def update(self,timesteps,meshes,replace=False):
   if self.capture:
    index=len(record['updates']);folder=CASE/'windows';folder.mkdir(exist_ok=True)
    np.savez(folder/f'{index:02}-native.npz',vertices=np.stack([m.vertices for m in meshes]),faces=meshes[0].faces,timesteps=timesteps.detach().cpu().numpy())
    record['updates'].append(dict(window=index,timesteps=timesteps.detach().cpu().tolist(),replaced=[float(t) for t in timesteps if self.get_timestep_index(float(t)) is not None]))
   super().update(timesteps=timesteps,meshes=meshes,replace=True)
 record.update(load_seconds=time.time()-record['started']-record['imports_seconds'],updates=[],decodes={});save()
 with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
  for name,bank_type in [('replay',MeshBank),('reanchor',ReplacingBank)]:
   record.update(status='decoding_'+name);save();start=time.time()
   bank=bank_type();bank.update(timesteps=torch.from_numpy(a['timesteps']),meshes=[anchor.copy()])
   if name=='reanchor':bank.capture=True
   bank=pipeline.generate_mesh_animation(latent_bank=lb,mesh_bank=bank)
   meshes,_=bank.get_ordered(device='cpu');assert len(meshes)==31
   out=CASE/name/'output';out.mkdir(parents=True)
   vp,fp=save_deformation(meshes,path=str(out/'deformations'));v=np.load(vp);f=np.load(fp)
   assert np.isfinite(v).all() and hashes==[th(t) for t in lb.items]
   digests={Path(n).name:sha(Path(n)) for n in [vp,fp]}
   if name=='replay':assert digests==protocol['baseline_output_hashes'],'Decoder-only replay differs from frozen baseline; stop before candidate'
   record['decodes'][name]=dict(seconds=time.time()-start,hashes=digests,vertices_shape=list(v.shape),faces_shape=list(f.shape),latents_unchanged=True);save()
 record.update(status='completed_needs_visual_review',elapsed_seconds=time.time()-record['started'],peak_gpu_bytes=torch.cuda.max_memory_allocated());save()
 files=[p for p in CASE.rglob('*') if p.is_file() and p.name not in ['protocol.json','manifest.json'] and 'checkpoint' not in p.relative_to(CASE).parts]
 (CASE/'manifest.json').write_text(json.dumps({str(p.relative_to(CASE)):sha(p) for p in files},indent=2)+'\n')
except Exception as exc:
 (CASE/'failure-traceback.txt').write_text(traceback.format_exc());record.update(status='failed',error_type=type(exc).__name__,error=str(exc));save();raise
