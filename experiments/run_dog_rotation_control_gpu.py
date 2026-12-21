"""Three controlled predictions, one shared generated anchor; capture decoder windows."""
from pathlib import Path
import copy,hashlib,json,time,traceback
ROOT=Path('/workspace/animagic_actionmesh');CASE=Path('/tmp/animagic_dog_rotation_control')
record=dict(status='importing',started=time.time(),anchor_generations=0,stage1_calls=0,stage2_calls=0,cases={})
def save():(CASE/'run-record.json').write_text(json.dumps(record,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (CASE/'run-record.json').exists(),'Reconcile, never blindly repeat'
save()
try:
 import numpy as np
 import torch
 from omegaconf import OmegaConf
 from actionmesh.pipeline import ActionMeshPipeline
 from actionmesh.io.video_input import load_frames
 from actionmesh.io.mesh_io import save_deformation
 protocol=json.loads((CASE/'protocol.json').read_text());names=protocol['cases']
 assert sha(ROOT/'source/actionmesh/pipeline.py')==protocol['pipeline_sha256']
 for name in names:
  assert {p.name:sha(p) for p in sorted((CASE/name/'input').glob('*.png'))}==protocol['input_hashes'][name]
 upstream=CASE/'upstream'
 for rel in ['pipeline.py','configs/actionmesh.yaml','model/utils/storage.py','model/utils/timesteps.py','io/mesh_io.py','preprocessing/image_processor.py','preprocessing/background_removal.py','io/video_input.py']:
  dst=upstream/rel;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/'source/actionmesh'/rel).read_bytes())
 record.update(status='loading',gpu=torch.cuda.get_device_name(0),torch=torch.__version__);save()
 pipeline=ActionMeshPipeline(config_name='actionmesh.yaml',config_dir=str(ROOT/'source/actionmesh/configs'),dtype=torch.bfloat16,lazy_loading=False).to('cuda')
 assert pipeline.cfg.sliding_window_denoiser==15 and pipeline.cfg.sliding_window_autoencoder==15 and pipeline.cfg.subsampling_level==1
 pipeline.cfg.sliding_window_autoencoder=8
 (CASE/'resolved-config.yaml').write_text(OmegaConf.to_yaml(pipeline.cfg,resolve=True))
 datasets={name:load_frames(str(CASE/name/'input'),max_frames=31) for name in names}
 rgba=[frame for name in names for frame in datasets[name].frames]
 # Shared native preprocessing avoids per-case crop/scale differences. Exact alpha
 # is already available. The subsequent pipeline calls receive these same pixels.
 rgba=pipeline.background_removal.process_images(rgba)
 processed=pipeline.image_process.process_images(rgba)
 assert all(np.array_equal(np.array(processed[0]),np.array(processed[j*31])) for j in range(3))
 for j,name in enumerate(names):
  datasets[name].frames=processed[j*31:(j+1)*31]
  folder=CASE/name/'processed';folder.mkdir()
  for i,frame in enumerate(datasets[name].frames):frame.save(folder/f'{i:04d}.png')
 pipeline.background_removal.process_images=lambda frames:frames
 pipeline.image_process.process_images=lambda frames:frames
 native_init=pipeline.init_banks_from_anchor;native_decode=pipeline.generate_mesh_animation;native_window=pipeline._decode_displacement
 shared=None;active=None;window_index=0
 def init_shared(input,seed):
  global shared
  if shared is None:
   shared=copy.deepcopy(native_init(input,seed));record['anchor_generations']+=1;save()
  return copy.deepcopy(shared)
 pipeline.init_banks_from_anchor=init_shared
 def window_capture(**kwargs):
  global window_index
  meshes=native_window(**kwargs)
  wt=kwargs['window_timesteps'].detach().cpu().numpy().ravel()
  alpha=kwargs['target_alphas'].detach().cpu().numpy().ravel()
  times=wt.min()+alpha*(wt.max()-wt.min())
  folder=CASE/active/'windows';folder.mkdir(exist_ok=True)
  vp,fp=save_deformation(meshes,path=str(folder/f'{window_index:02d}'))
  save_deformation([kwargs['anchor_mesh']],path=str(folder/f'{window_index:02d}-anchor'))
  (folder/f'{window_index:02d}-times.json').write_text(json.dumps(dict(input_times=wt.tolist(),output_times=times.tolist()),indent=2)+'\n')
  window_index+=1
  return meshes
 pipeline._decode_displacement=window_capture
 def checkpoint_decode(latent_bank,mesh_bank,**kwargs):
  global window_index
  record.update(status=active+'_decoding');record['stage1_calls']+=1;save()
  folder=CASE/active/'checkpoint';folder.mkdir()
  torch.save(dict(items=[t.detach().cpu().clone() for t in latent_bank.items],timesteps=list(latent_bank.timesteps),empty_dims=latent_bank.empty_dims),folder/'motion-latents.pt')
  anchors,times=mesh_bank.get_ordered(device='cpu');assert len(anchors)==1
  np.savez(folder/'anchor-native.npz',vertices=anchors[0].vertices,faces=anchors[0].faces,timesteps=times.numpy())
  window_index=0
  result=native_decode(latent_bank=latent_bank,mesh_bank=mesh_bank,**kwargs)
  record['stage2_calls']+=1;save()
  return result
 pipeline.generate_mesh_animation=checkpoint_decode
 record.update(load_seconds=time.time()-record['started']);save()
 with torch.inference_mode():
  for name in names:
   active=name;start=time.time();record.update(status=name+'_predicting');save()
   meshes=pipeline(input=datasets[name],seed=protocol['seed'])
   out=CASE/name/'output';out.mkdir()
   vp,fp=save_deformation(meshes,path=str(out/'deformations'))
   v=np.load(vp);assert len(v)==31 and np.isfinite(v).all()
   record['cases'][name]=dict(seconds=time.time()-start,vertices_shape=list(v.shape),hashes={Path(p).name:sha(Path(p)) for p in [vp,fp]});save()
 assert record['anchor_generations']==1 and record['stage1_calls']==record['stage2_calls']==3
 assert len({np.load(CASE/n/'output/deformations_vertices.npy')[0].tobytes() for n in names})==1
 record.update(status='completed_needs_visual_review',elapsed_seconds=time.time()-record['started'],peak_gpu_bytes=torch.cuda.max_memory_allocated());save()
 files=[p for p in CASE.rglob('*') if p.is_file() and 'input' not in p.relative_to(CASE).parts and p.name not in ['protocol.json','manifest.json']]
 (CASE/'manifest.json').write_text(json.dumps({str(p.relative_to(CASE)):sha(p) for p in files},indent=2)+'\n')
except Exception as exc:
 (CASE/'failure-traceback.txt').write_text(traceback.format_exc());record.update(status='failed',error_type=type(exc).__name__,error=str(exc));save();raise
