"""Bounded latent optimization through a frozen ActionMesh decoder; no hard pose insertion."""
from pathlib import Path
import hashlib,json,sys,time,traceback
CASE=Path(__file__).resolve().parent;ROOT=Path('/workspace/animagic_actionmesh')
sys.path.insert(0,str(ROOT/'source/third_party/TripoSG'))
record=dict(status='importing',started=time.time(),stage0_calls=0,stage1_windows=[],stage2_decodes=[],frames=[],optimizer_steps=[])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(CASE/n).write_text(json.dumps(x,indent=2)+'\n')
def save():
 write('run-record.tmp.json',record);(CASE/'run-record.tmp.json').replace(CASE/'run-record.json')
assert not (CASE/'run-record.json').exists(),'Reconcile before retry'
save()
try:
 import gc,types
 import numpy as np
 import torch
 import trimesh
 from torch.utils.checkpoint import checkpoint
 from actionmesh.pipeline import ActionMeshPipeline
 from actionmesh.io.mesh_io import save_deformation
 from actionmesh.model.utils.storage import LatentBank,MeshBank
 from actionmesh.preprocessing.mesh_processor import get_mesh_features
 from soft_latent_geometry import geometry_terms,surface_loss,project_relative_rms_
 def th(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
 def wh(model):return {n:th(t) for n,t in model.state_dict().items()}
 pr=json.loads((CASE/'protocol.json').read_text())
 assert sha(Path(__file__))==pr['worker_sha256']
 for n,h in pr['input_hashes'].items():assert sha(CASE/n)==h,n
 for n,h in pr['upstream_hashes'].items():assert sha(ROOT/'source'/n)==h,n
 for n in ['actionmesh/model/temporal_autoencoder.py','actionmesh/model/utils/block.py','actionmesh/model/utils/attention_processor.py']:
  p=CASE/'upstream'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/'source'/n).read_bytes())
 cp=torch.load(CASE/'checkpoint/motion-latents.pt',map_location='cpu',weights_only=True)
 original_hashes=[th(t) for t in cp['items']]
 record.update(status='loading_decoder',imports_seconds=time.time()-record['started'],gpu=torch.cuda.get_device_name(0),torch=torch.__version__);save()
 pipe=ActionMeshPipeline(config_name='actionmesh.yaml',config_dir=str(ROOT/'source/actionmesh/configs'),dtype=torch.bfloat16,lazy_loading=True).to('cuda')
 pipe.cfg.sliding_window_autoencoder=8
 pipe._load_temporal_vae();model=pipe.temporal_3D_vae.eval().requires_grad_(False);model.verbose=False
 weights=wh(model)
 anchor=np.load(CASE/'checkpoint/anchor-native.npz');times=torch.tensor(cp['timesteps'])
 def full_decode(name,items):
  record['status']='stage2_'+name;save();start=time.time()
  with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
   lb=LatentBank(empty_dims=cp['empty_dims']);lb.update(timesteps=times,latents=torch.stack(items).to('cuda'))
   mb=MeshBank();mb.update(timesteps=times[:1],meshes=[trimesh.Trimesh(vertices=anchor['vertices'].copy(),faces=anchor['faces'].copy(),process=False)])
   meshes,ts=pipe.generate_mesh_animation(latent_bank=lb,mesh_bank=mb).get_ordered(device='cpu')
   assert len(meshes)==31 and ts.tolist()==cp['timesteps']
   out=CASE/name;out.mkdir();vp,fp=save_deformation(meshes,path=str(out/'deformations'))
  record['stage2_decodes'].append(dict(name=name,seconds=time.time()-start));save()
  return meshes,np.load(vp),np.load(fp)
 baseline_meshes,bv,bf=full_decode('baseline_replay',cp['items'])
 expected=np.load(CASE/'baseline/deformations_vertices.npy')
 error=float(abs(bv-expected).max());control=dict(max_coordinate_error=error,vertices_exact=bool(np.array_equal(bv,expected)),faces_exact=bool(np.array_equal(bf,np.load(CASE/'baseline/deformations_faces.npy'))),passed=error<=pr['gates']['baseline_replay_max_abs'])
 write('stage2-control.json',control);assert control['passed'] and control['faces_exact'],'Baseline replay failed'
 fit=np.load(CASE/'checkpoint/fit-samples.npz')
 ids=fit['query_ids'];query=get_mesh_features(baseline_meshes[8],with_normals=True)[ids][None].to('cuda')
 base=torch.stack(cp['items'][8:24])[None].to('cuda').float()
 scale=base[:,8:12].square().mean((-2,-1),keepdim=True).sqrt().detach()
 delta=torch.zeros_like(base[:,8:12],requires_grad=True)
 window_times=times[8:24][None].to('cuda');source=torch.zeros(1,device='cuda')
 gf=torch.tensor(fit['geometry_faces'],device='cuda',dtype=torch.long);sf=torch.tensor(fit['surface_faces'],device='cuda',dtype=torch.long)
 sw=torch.tensor(fit['surface_weights'],device='cuda');target=torch.tensor(fit['target'],device='cuda')
 lengths=torch.tensor(fit['rest_lengths'],device='cuda');areas=torch.tensor(fit['rest_areas'],device='cuda')
 reference=torch.tensor(fit['baseline_native'],device='cuda');height=pr['height'];w=pr['loss_weights']
 def current():return torch.cat([base[:,:8],base[:,8:12]+scale*delta,base[:,12:]],dim=1)
 def predict(i):
  with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
   value=model(latent=current(),framestep=window_times,source_alpha=source,
    target_alphas=torch.tensor([[(i-8)/15]],device='cuda'),query=query)
  return value[0,0].float()
 # Before adding checkpointing, verify this exact query route reproduces saved vertices.
 with torch.no_grad():
  subset_errors={i:float((predict(i)-reference[i]).abs().max()) for i in pr['target_frames']}
 write('subset-control.json',dict(errors=subset_errors,passed=max(subset_errors.values())<=pr['gates']['subset_forward_max_abs']))
 assert max(subset_errors.values())<=pr['gates']['subset_forward_max_abs'],'Subset forward mismatch'
 original_kv=model.fwd_kv_cache
 def checkpointed(self,hidden_states,freqs_rot):
  for block in self.blocks[:-1]:
   hidden_states=checkpoint(lambda h,b=block:b(h,freqs_rot=freqs_rot),hidden_states,use_reentrant=False)
  return hidden_states
 model.fwd_kv_cache=types.MethodType(checkpointed,model)
 def terms(i):
  y=predict(i);stretch,collapse=geometry_terms(y,gf,lengths,areas)
  fidelity=((y-reference[i])/height).square().sum(-1).mean()
  surface=surface_loss((y[sf]*sw[:,:,None]).sum(1),target,height) if i==17 else y.new_zeros(())
  loss=w['surface']*surface+w['stretch']*stretch+w['collapse']*collapse+w['fidelity']*fidelity
  return loss,dict(surface=surface,stretch=stretch,collapse=collapse,fidelity=fidelity)
 record['status']='gradient_preflight';save()
 loss,components=terms(17);loss.backward()
 grad=delta.grad
 check=dict(loss=float(loss.detach()),gradient_norm=float(grad.norm()),finite=bool(torch.isfinite(grad).all()),model_weights_frozen=all(not p.requires_grad for p in model.parameters()))
 check['passed']=check['finite'] and check['gradient_norm']>0 and check['model_weights_frozen']
 write('gradient-control.json',check);assert check['passed'],'Gradient unavailable'
 del loss,components,grad;delta.grad=None;gc.collect();torch.cuda.empty_cache()
 optimizer=torch.optim.Adam([delta],lr=pr['learning_rate'])
 for step in range(pr['steps']):
  record['status']=f'optimizing_{step+1}_of_{pr["steps"]}';save();start=time.time();optimizer.zero_grad(set_to_none=True);metrics={}
  for i in pr['target_frames']:
   loss,parts=terms(i)
   # Shape target is present once; geometry/fidelity are averaged across four poses.
   objective=(loss-w['surface']*parts['surface'])/len(pr['target_frames'])+w['surface']*parts['surface']
   objective.backward()
   metrics[i]={k:float(v.detach()) for k,v in parts.items()};del loss,parts,objective
  prior=w['latent']*delta.square().mean();prior.backward()
  assert torch.isfinite(delta.grad).all(),'Nonfinite optimization gradient'
  gradient_norm=float(delta.grad.norm());optimizer.step();project_relative_rms_(delta,pr['relative_latent_rms_cap'])
  assert torch.isfinite(delta).all()
  rms=delta.detach().square().mean((-2,-1)).sqrt().cpu().tolist()
  record['optimizer_steps'].append(dict(step=step+1,pre_update_metrics=metrics,gradient_norm=gradient_norm,relative_latent_rms=rms,seconds=time.time()-start))
  torch.save(delta.detach().cpu(),CASE/'latest-normalized-delta.pt');save()
 # Use the final fixed iteration, not the best-looking iteration.
 final_metrics={}
 with torch.no_grad():
  for i in pr['target_frames']:
   _,parts=terms(i);final_metrics[i]={k:float(v) for k,v in parts.items()}
 write('fit-metrics.json',dict(initial=record['optimizer_steps'][0]['pre_update_metrics'],final=final_metrics,steps=pr['steps'],selection='Fixed final iteration, no sweep or best-frame selection'))
 new_items=[x.clone() for x in cp['items']]
 updated=(base[:,8:12]+scale*delta).detach().cpu()[0]
 for j,i in enumerate(pr['optimized_frames']):new_items[i]=updated[j].to(cp['items'][i].dtype)
 assert all(th(new_items[i])==original_hashes[i] for i in range(31) if i not in pr['optimized_frames'])
 torch.save(dict(items=new_items,timesteps=cp['timesteps'],empty_dims=cp['empty_dims']),CASE/'candidate-latents.pt')
 model.fwd_kv_cache=original_kv
 record['weights_unchanged']=weights==wh(model);assert record['weights_unchanged']
 _,cv,cf=full_decode('candidate',new_items)
 assert np.array_equal(cf,bf) and np.array_equal(cv[:16],bv[:16]) and np.isfinite(cv).all()
 del optimizer,delta,base,scale,query,model,original_kv;pipe._unload_model('temporal_3D_vae');gc.collect();torch.cuda.empty_cache()
 from triposg.models.autoencoders import TripoSGVAEModel
 from triposg.inference_utils import flash_extract_geometry
 record['status']='loading_spatial_readout';save()
 vae=TripoSGVAEModel.from_pretrained(str(ROOT/'source/pretrained_weights/TripoSG/vae'),local_files_only=True).to('cuda',dtype=torch.float16).eval();vae.set_flash_decoder()
 (CASE/'independent').mkdir()
 for i in pr['optimized_frames']:
  record['status']=f'spatial_frame_{i}';save();start=time.time()
  with torch.inference_mode():
   pair=flash_extract_geometry(new_items[i][None].to('cuda',dtype=torch.float16),vae,bounds=(-1.005,-1.005,-1.005,1.005,1.005,1.005),octree_depth=9)[0]
  v,f=np.asarray(pair[0],dtype=np.float32),np.asarray(pair[1],dtype=np.int32)
  assert np.isfinite(v).all() and f.min()>=0 and f.max()<len(v)
  exported=v[:,[2,0,1]].copy();exported[:,0]*=-1
  path=CASE/f'independent/{i:04d}.npz';np.savez_compressed(path,vertices=exported,faces=f)
  record['frames'].append(dict(frame=i,sha256=sha(path),seconds=time.time()-start));save()
 assert original_hashes==[th(t) for t in cp['items']]
 record.update(status='completed_needs_visual_review',result='candidate_generated',elapsed_seconds=time.time()-record['started'],peak_gpu_bytes=torch.cuda.max_memory_allocated(),original_latents_unchanged=True,unchanged_latent_frames=[i for i in range(31) if i not in pr['optimized_frames']]);save()
 files=[p for p in CASE.rglob('*') if p.is_file() and p.name not in ['protocol.json','manifest.json'] and p.relative_to(CASE).parts[0] not in ['input','checkpoint','baseline']]
 write('manifest.json',{str(p.relative_to(CASE)):sha(p) for p in files})
except Exception as exc:
 (CASE/'failure-traceback.txt').write_text(traceback.format_exc());record.update(status='failed',error_type=type(exc).__name__,error=str(exc));save();raise
