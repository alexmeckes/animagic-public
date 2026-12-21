"""Direct spatial-field guidance of existing ActionMesh latents; optional reviewed tracking."""
from pathlib import Path
import hashlib,json,sys,time,traceback
CASE=Path(__file__).resolve().parent;ROOT=Path('/workspace/animagic_actionmesh')
sys.path.insert(0,str(ROOT/'source/third_party/TripoSG'))
record=dict(status='importing',started=time.time(),stage0_calls=0,stage1_calls=0,stage2_decodes=[],frames=[],fit=[])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(CASE/n).write_text(json.dumps(x,indent=2)+'\n')
def save():
 write('run-record.tmp.json',record);(CASE/'run-record.tmp.json').replace(CASE/'run-record.json')
def manifest(name):
 files=[p for p in CASE.rglob('*') if p.is_file() and p.name not in ['protocol.json','manifest.json','shape-manifest.json','run-record.tmp.json'] and p.relative_to(CASE).parts[0] not in ['input','checkpoint','baseline','targets','teacher-latents']]
 write(name,{str(p.relative_to(CASE)):sha(p) for p in files if name!='shape-manifest.json' or p.name!='run-record.json'})
assert not (CASE/'run-record.json').exists(),'Reconcile before any retry'
save()
try:
 import gc
 import numpy as np
 import torch
 import trimesh
 from triposg.models.autoencoders import TripoSGVAEModel
 from triposg.inference_utils import flash_extract_geometry
 from spatial_field_guidance import field_divergence,project_delta_
 def th(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
 def wh(model):return {n:th(t) for n,t in model.state_dict().items()}
 pr=json.loads((CASE/'protocol.json').read_text());assert sha(Path(__file__))==pr['worker_sha256']
 for n,h in pr['input_hashes'].items():assert sha(CASE/n)==h,n
 for n,h in pr['upstream_hashes'].items():assert sha(ROOT/'source'/n)==h,n
 cp=torch.load(CASE/'checkpoint/motion-latents.pt',map_location='cpu',weights_only=True);hashes=[th(t) for t in cp['items']]
 record.update(status='loading_spatial_decoder',imports_seconds=time.time()-record['started'],gpu=torch.cuda.get_device_name(0),torch=torch.__version__);save()
 vae,info=TripoSGVAEModel.from_pretrained(str(ROOT/'source/pretrained_weights/TripoSG/vae'),local_files_only=True,output_loading_info=True)
 write('vae-loading.json',info);assert not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs')
 vae=vae.to(device='cuda',dtype=torch.float16).eval().requires_grad_(False);vae.set_flash_decoder();weights=wh(vae)
 def field(z,q):
  vae.decoder.set_topk(False)
  return vae.decode(z.to(dtype=torch.float16),q.to(dtype=torch.float16),num_chunks=16384).sample.float()
 def extract(z,p):
  with torch.inference_mode():
   pair=flash_extract_geometry(z.to('cuda',dtype=torch.float16),vae,bounds=(-1.005,-1.005,-1.005,1.005,1.005,1.005),octree_depth=9)[0]
  v,f=np.asarray(pair[0],dtype=np.float32),np.asarray(pair[1],dtype=np.int32);assert np.isfinite(v).all() and f.min()>=0 and f.max()<len(v)
  v=v[:,[2,0,1]].copy();v[:,0]*=-1;np.savez_compressed(p,vertices=v,faces=f);return v,f
 record['status']='baseline_spatial_replay';save()
 v,f=extract(cp['items'][17][None],CASE/'baseline17-replay.npz')
 expected=np.load(CASE/'checkpoint/baseline17.npz')
 control=dict(vertices_exact=bool(np.array_equal(v,expected['vertices'])),faces_exact=bool(np.array_equal(f,expected['faces'])))
 control['passed']=control['vertices_exact'] and control['faces_exact'];write('spatial-control.json',control);assert control['passed'],'Spatial replay drift'
 new=[t.clone() for t in cp['items']];history={};checks={};heldout={}
 for i in pr['optimized_frames']:
  start=time.time();record['status']=f'preflight_shape_{i}';save()
  data=np.load(CASE/f'checkpoint/queries-{i:04d}.npz')
  q=torch.tensor(data['student'][None],device='cuda');tq=torch.tensor(data['teacher'][None],device='cuda')
  hq=torch.tensor(data['heldout_student'][None],device='cuda');htq=torch.tensor(data['heldout_teacher'][None],device='cuda')
  base=cp['items'][i][None].to('cuda').float();scale=base.square().mean().sqrt().detach();delta=torch.zeros_like(base,requires_grad=True)
  teacher=torch.load(CASE/f'teacher-latents/{i:04d}.pt',map_location='cpu',weights_only=True).to('cuda',dtype=torch.float16)
  with torch.no_grad():
   target=field(teacher,tq);held_target=field(teacher,htq)
   # Verify public and cached decoder-query routes before gradient fitting.
   z=vae.post_quant(base.half());query=vae.embedder(q[:,:512].half())
   vae.decoder.set_topk(False);direct,cache=vae.decoder(z,query)
   vae.decoder.set_topk(False);cached,_=vae.decoder(z,query,cache)
   public=field(base,q[:,:512]);query_error=max(float((cached-direct).abs().max()),float((cached.float()-public).abs().max()))
   before_field=field(base,hq)
   heldout[i]=dict(initial_kl=float(field_divergence(before_field,held_target)),initial_sign_disagreement=float(((before_field>0)!=(held_target>0)).float().mean()))
  loss=field_divergence(field(base+delta*scale,q),target);loss.backward()
  checks[i]=dict(query_max_abs=query_error,gradient_norm=float(delta.grad.norm()),finite=bool(torch.isfinite(delta.grad).all()),frozen=all(not p.requires_grad for p in vae.parameters()))
  checks[i]['passed']=query_error<=1e-5 and checks[i]['finite'] and checks[i]['gradient_norm']>0 and checks[i]['frozen']
  write('gradient-controls.json',checks);assert checks[i]['passed'],'Query or gradient control failed'
  optimizer=torch.optim.Adam([delta],lr=pr['learning_rate']);rows=[]
  for step in range(pr['steps']):
   optimizer.zero_grad(set_to_none=True)
   logits=field(base+scale*delta,q);geometry=field_divergence(logits,target)
   prior=pr['latent_prior_weight']*delta.square().mean();objective=geometry+prior
   objective.backward();assert torch.isfinite(delta.grad).all(),'Nonfinite gradient'
   optimizer.step();project_delta_(delta,pr['relative_latent_rms_cap']);assert torch.isfinite(delta).all()
   rows.append(dict(step=step+1,pre_update_field_kl=float(geometry.detach()),pre_update_prior=float(prior.detach()),relative_delta_rms=float(delta.detach().square().mean().sqrt())))
   record['status']=f'fit_shape_{i}_step_{step+1}';save()
  with torch.no_grad():
   value=base+scale*delta;final_field=field(value,hq)
   heldout[i].update(final_kl=float(field_divergence(final_field,held_target)),final_sign_disagreement=float(((final_field>0)!=(held_target>0)).float().mean()),final_fit_kl=float(field_divergence(field(value,q),target)))
  new[i]=value[0].detach().cpu().to(cp['items'][i].dtype);history[i]=rows
  write('optimization-history.json',history);write('heldout-field.json',heldout)
  torch.save(dict(items=new,timesteps=cp['timesteps'],empty_dims=cp['empty_dims']),CASE/'candidate-latents.pt')
  record['fit'].append(dict(frame=i,steps=len(rows),seconds=time.time()-start,relative_latent_rms=float(delta.detach().square().mean().sqrt())));save()
  del optimizer,delta,base,teacher,query,z,cache,direct,cached,public,loss,logits,objective,geometry,prior,value,q,tq,hq,htq,target,held_target,before_field,final_field
  gc.collect();torch.cuda.empty_cache()
 (CASE/'independent').mkdir()
 for i in pr['optimized_frames']:
  record['status']=f'spatial_frame_{i}';save();p=CASE/f'independent/{i:04d}.npz';extract(new[i][None],p)
  record['frames'].append(dict(frame=i,sha256=sha(p)));save()
 record['spatial_weights_unchanged']=weights==wh(vae);assert record['spatial_weights_unchanged']
 assert all(th(new[i])==hashes[i] for i in range(31) if i not in pr['optimized_frames'])
 record['status']='awaiting_shape_review';save();write('shape-stage-record.json',record);manifest('shape-manifest.json')
 del vae;gc.collect();torch.cuda.empty_cache()
 review_deadline=time.time()+360
 while not (CASE/'tracking-decision.json').exists() and time.time()<review_deadline:time.sleep(2)
 decision=json.loads((CASE/'tracking-decision.json').read_text()) if (CASE/'tracking-decision.json').exists() else dict(run_tracking=False,reason='Shape review deadline elapsed')
 if decision.get('run_tracking'):
  assert decision['protocol_sha256']==sha(CASE/'protocol.json')
  from actionmesh.pipeline import ActionMeshPipeline
  from actionmesh.model.utils.storage import LatentBank,MeshBank
  from actionmesh.io.mesh_io import save_deformation
  pipe=ActionMeshPipeline(config_name='actionmesh.yaml',config_dir=str(ROOT/'source/actionmesh/configs'),dtype=torch.bfloat16,lazy_loading=True).to('cuda');pipe.cfg.sliding_window_autoencoder=8;pipe._load_temporal_vae()
  model_weights=wh(pipe.temporal_3D_vae);anchor=np.load(CASE/'checkpoint/anchor-native.npz');times=torch.tensor(cp['timesteps'])
  for name,items in [('baseline_replay',cp['items']),('candidate',new)]:
   record['status']='stage2_'+name;save();start=time.time()
   with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
    lb=LatentBank(empty_dims=cp['empty_dims']);lb.update(timesteps=times,latents=torch.stack(items).to('cuda'))
    mb=MeshBank();mb.update(timesteps=times[:1],meshes=[trimesh.Trimesh(vertices=anchor['vertices'].copy(),faces=anchor['faces'].copy(),process=False)])
    meshes,ts=pipe.generate_mesh_animation(latent_bank=lb,mesh_bank=mb).get_ordered(device='cpu');assert len(meshes)==31 and ts.tolist()==cp['timesteps']
    out=CASE/name;out.mkdir();vp,fp=save_deformation(meshes,path=str(out/'deformations'))
    vertices,faces=np.load(vp),np.load(fp);assert np.isfinite(vertices).all()
    if name=='baseline_replay':
     e=np.load(CASE/'baseline/deformations_vertices.npy');control=dict(vertices_exact=bool(np.array_equal(e,vertices)),faces_exact=bool(np.array_equal(faces,np.load(CASE/'baseline/deformations_faces.npy'))),max_abs=float(abs(e-vertices).max()))
     control['passed']=control['max_abs']<=1e-5 and control['faces_exact'];write('stage2-control.json',control);assert control['passed']
    else:assert np.array_equal(vertices[:16],np.load(CASE/'baseline/deformations_vertices.npy')[:16])
   record['stage2_decodes'].append(dict(name=name,seconds=time.time()-start));save()
  record['tracking_weights_unchanged']=model_weights==wh(pipe.temporal_3D_vae);assert record['tracking_weights_unchanged']
 record.update(status='completed_needs_visual_review',tracking_ran=bool(decision.get('run_tracking')),tracking_decision=decision,elapsed_seconds=time.time()-record['started'],peak_gpu_bytes=torch.cuda.max_memory_allocated(),original_latents_unchanged=hashes==[th(t) for t in cp['items']]);save();manifest('manifest.json')
except Exception as exc:
 (CASE/'failure-traceback.txt').write_text(traceback.format_exc());record.update(status='failed',error_type=type(exc).__name__,error=str(exc));save();raise
