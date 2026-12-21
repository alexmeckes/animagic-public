"""Bounded Stage-I adaptation with paired-point and actual AI-hop controls."""
from pathlib import Path
import hashlib,json,sys,time,traceback,gc
CASE=Path(__file__).resolve().parent;ROOT=Path('/workspace/animagic_actionmesh')
sys.path.insert(0,str(ROOT/'source/third_party/TripoSG'))
record=dict(status='importing',started=time.time(),encoder_calls=0,optimizer_steps=0,stage1_windows=[],stage2_calls=0,outputs=[])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(CASE/n).write_text(json.dumps(x,indent=2)+'\n')
def save():
 write('run-record.tmp.json',record);(CASE/'run-record.tmp.json').replace(CASE/'run-record.json')
def manifest(n):
 files=[p for p in CASE.rglob('*') if p.is_file() and p.relative_to(CASE).parts[0]!='input' and p.name not in ['manifest.json','preflight-manifest.json','run-record.tmp.json']]
 write(n,{str(p.relative_to(CASE)):sha(p) for p in files})
assert not (CASE/'run-record.json').exists();save()
try:
 import types
 import numpy as np
 import torch
 from PIL import Image
 from triposg.models.autoencoders import TripoSGVAEModel
 from triposg.inference_utils import flash_extract_geometry
 from actionmesh.pipeline import ActionMeshPipeline
 from actionmesh.io.video_input import ActionMeshInput
 from actionmesh.model.utils.storage import LatentBank
 from temporal_predictor_adapter import attach,adapter_state,enable,flow_example,flow_loss
 from turn_hop_pose_anchor_geometry import roundtrip_metrics
 pr=json.loads((CASE/'protocol.json').read_text());assert sha(Path(__file__))==pr['worker_sha256']
 for n,h in pr['input_hashes'].items():assert sha(CASE/n)==h,n
 for n,h in pr['upstream_hashes'].items():assert sha(ROOT/'source'/n)==h,n
 def th(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
 def wh(m,base_only=False):
  h=hashlib.sha256()
  for n,t in m.named_parameters():
   if base_only and t.requires_grad:continue
   h.update(n.replace('.base.','.').encode());h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
  return h.hexdigest()
 def load_vae():
  m,info=TripoSGVAEModel.from_pretrained(str(ROOT/'source/pretrained_weights/TripoSG/vae'),local_files_only=True,output_loading_info=True)
  assert not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs')
  m=m.to(device='cuda',dtype=torch.float16).eval().requires_grad_(False);m.set_flash_decoder();return m
 def extract(m,z,name):
  with torch.inference_mode():pair=flash_extract_geometry(z.to(device='cuda',dtype=torch.float16),m,bounds=[-1.005]*3+[1.005]*3,octree_depth=9)[0]
  v,f=np.asarray(pair[0],dtype='float32'),np.asarray(pair[1],dtype='int32');assert np.isfinite(v).all() and f.min()>=0 and f.max()<len(v)
  v=v[:,[2,0,1]].copy();v[:,0]*=-1;p=CASE/name;p.parent.mkdir(exist_ok=True)
  np.savez_compressed(p,vertices=v,faces=f);record['outputs'].append(dict(name=name,sha256=sha(p)));save();return v,f
 if 'resume' in pr:
  from diso import DiffDMC
  from actionmesh_grid_coordinates import correct_native
  record['status']='analytic_grid_control';save()
  axis=torch.linspace(-1.005,1.005,64,device='cuda');q=torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),dim=-1)
  center=torch.tensor([.13,-.17,.21],device='cuda');radius=.43
  sdf=(torch.linalg.vector_norm(q-center,dim=-1)-radius).contiguous()
  with torch.no_grad():vv,ff=DiffDMC(dtype=torch.float32).cuda()(sdf,deform=None,return_quads=False,normalize=False)
  vv=vv.detach().cpu().numpy();used=np.unique(ff.detach().cpu().numpy());raw=vv[used]/64*2.01-1.005;fixed=correct_native(raw,depth=6)
  errors={n:float(np.max(np.abs(np.linalg.norm(v-np.array([.13,-.17,.21]),axis=1)-radius))) for n,v in [('raw',raw),('corrected',fixed)]}
  control=dict(errors=errors,passed=errors['corrected']<.004 and errors['corrected']<errors['raw']/3,meaning='Off-center analytic sphere; no dog registration or learned field.')
  write('analytic-grid-control.json',control);assert control['passed'],control
  del sdf,q,vv,ff;torch.cuda.empty_cache()
  encoded=torch.load(CASE/'encoded-poses.pt',map_location='cpu',weights_only=True);assert encoded.shape==(31,1024,64) and torch.isfinite(encoded).all();latents=list(encoded.unbind())
  gates=json.loads((CASE/'roundtrip-gates.json').read_text());assert all(g['passed'] for g in gates.values())
  vh=pr['resume']['spatial_weights_sha256'];record.update(reused_encoder_calls=31,spatial_weights_sha256=vh,preflight_numeric_passed=True)
  record['outputs']=[dict(name=f'preflight/{i:04d}.npz',sha256=sha(CASE/f'preflight/{i:04d}.npz')) for i in pr['preflight_frames']]
  decision=json.loads((CASE/'training-decision.json').read_text());assert decision['protocol_sha256']==sha(CASE/'protocol.json')
  for n,h in decision['reviewed_artifact_hashes'].items():assert sha(CASE/n)==h,n
 else:
  record.update(status='encoding_paired_points',imports_seconds=time.time()-record['started'],gpu=torch.cuda.get_device_name(),torch=torch.__version__);save()
  data=np.load(CASE/'input/paired-points.npz');truth=np.load(CASE/'input/truth.npz');vae=load_vae();vh=wh(vae)
  indices=torch.from_numpy(data['query_indices']).cuda()
  def sample(self,x,num_tokens=1024,seed=None):
   assert x.shape==(1,32768,6) and num_tokens==1024;return x[:,indices]
  vae._sample_features=types.MethodType(sample,vae)
  latents=[];gates={}
  for i,features in enumerate(data['features']):
   record['status']=f'encode_{i:02d}';save()
   with torch.inference_mode():z=vae.encode(torch.from_numpy(features)[None].to(device='cuda',dtype=torch.float16),num_tokens=1024).latent_dist.mean.detach().cpu()
   assert z.shape==(1,1024,64) and torch.isfinite(z).all();latents.append(z[0]);record['encoder_calls']+=1
   torch.save(torch.stack(latents),CASE/'encoded-poses.pt')
   if i in pr['preflight_frames']:
    v,f=extract(vae,z,f'preflight/{i:04d}.npz')
    gates[i]=roundtrip_metrics(truth['vertices'][i],truth['faces'],v,f,pr['height'],pr['roundtrip_limits']);write('roundtrip-gates.json',gates)
  assert vh==wh(vae);record['spatial_weights_sha256']=vh;record['preflight_numeric_passed']=all(x['passed'] for x in gates.values());save()
  del vae;gc.collect();torch.cuda.empty_cache()
  if record['preflight_numeric_passed']:
   record['status']='awaiting_training_review';save();manifest('preflight-manifest.json')
   deadline=time.time()+360;decision={}
   while time.time()<deadline:
    if (CASE/'training-decision.json').exists():decision=json.loads((CASE/'training-decision.json').read_text());break
    time.sleep(3)
   assert not decision or decision['protocol_sha256']==sha(CASE/'protocol.json')
  else:decision=dict(run_training=False,reason='Frozen paired-shape roundtrip gate failed.')
 record['training_decision']=decision;save()
 if decision.get('run_training',False):
  pipeline=ActionMeshPipeline(config_name='actionmesh.yaml',config_dir=str(ROOT/'source/actionmesh/configs'),dtype=torch.bfloat16,lazy_loading=True).to('cuda')
  pipeline._load_image_encoder();context={}
  for name in ['side','quarter','ai']:
   record['status']='image_context_'+name;save();images=[Image.open(CASE/f'input/{name}/{i:04d}.png').convert('RGB') for i in range(31)]
   with torch.inference_mode():c=pipeline.image_encoder.encode_images(images)
   context[name]=c.detach().cpu().clone();torch.save(context[name],CASE/f'context-{name}.pt')
  assert th(context['ai'])==pr['ai_context_sha256'],'AI image-context drift'
  pipeline._unload_model('image_encoder');pipeline._load_temporal_denoiser();model=pipeline.temporal_3D_denoiser.eval().requires_grad_(False)
  cp=torch.load(CASE/'input/ai-latents.pt',map_location='cpu',weights_only=True);ai_hashes=[th(t) for t in cp['items']]
  wi=ActionMeshInput(frames=[Image.open(CASE/f'input/ai/{i:04d}.png') for i in pr['ai_frames']],timesteps=torch.tensor(pr['ai_frames'],dtype=torch.float32))
  def predict_ai(label):
   record['status']='ai_'+label;save();t=time.time();bank=LatentBank(empty_dims=cp['empty_dims'])
   bank.update(timesteps=torch.arange(16,dtype=torch.float32),latents=torch.stack(cp['items'][:16]).cuda())
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):z=pipeline._denoise_latents(input=wi,context=context['ai'][pr['ai_frames']].cuda(),latent_bank=bank,seed=45)
   z=z.reshape(16,2048,64).detach().cpu();torch.save(z,CASE/f'ai-{label}.pt');record['stage1_windows'].append(dict(name=label,frames=pr['ai_frames'],seconds=time.time()-t));save();return z
  baseline=predict_ai('baseline');err=max(float((baseline[j]-cp['items'][i]).abs().max()) for j,i in enumerate(pr['ai_frames']))
  write('ai-replay-control.json',dict(max_absolute_error=err,passed=err<=1e-5));assert err<=1e-5
  base_hash=wh(model);torch.manual_seed(pr['training']['seed']);module_names=attach(model,pr['training']['rank']);parameters=[p for p in model.parameters() if p.requires_grad]
  record.update(adapter_modules=module_names,trainable_parameters=sum(p.numel() for p in parameters));save()
  clean=torch.stack(latents).float().cuda();contexts={n:c.cuda() for n,c in context.items() if n!='ai'}
  def example(window,sigma,seed,known=1,view='quarter',drop=False):
   z=clean[window][None];gen=torch.Generator(device='cuda').manual_seed(seed);noise=torch.randn(z.shape,device='cuda',generator=gen)
   mask=torch.zeros((1,16),device='cuda');mask[:,:known]=1;x,target=flow_example(z,noise,sigma,mask)
   c=contexts[view][window][None];c=torch.zeros_like(c) if drop else c
   return dict(hidden_states=x,context=c,framestep=torch.tensor(window,device='cuda',dtype=torch.float32)[None],diffusion_time=torch.tensor([1000*sigma],device='cuda'),mask=mask),target,mask
  args,target,mask=example(pr['training']['windows'][0],.5,812)
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   enable(model,False);zero_ref=model(**args)[0];enable(model,True);zero_new=model(**args)[0]
  ze=float((zero_ref-zero_new).abs().max());write('zero-adapter-control.json',dict(max_absolute_error=ze,passed=ze==0));assert ze==0
  def evaluate():
   rows=[]
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    for w,window in enumerate(pr['training']['windows']):
     for j,sigma in enumerate([.2,.5,.8,.95]):
      args,target,mask=example(window,sigma,910+10*w+j);pred=model(**args)[0];loss=flow_loss(pred,target,mask)
      rows.append(dict(window=w,sigma=sigma,loss=float(loss)))
   return rows
  record['status']='heldout_before';save();write('heldout-before.json',evaluate())
  opt=torch.optim.AdamW(parameters,lr=pr['training']['learning_rate'],weight_decay=.01);rng=np.random.default_rng(pr['training']['seed']);history=[]
  for step in range(pr['training']['steps']):
   record['status']=f'training_{step:02d}';save();t=time.time();window=pr['training']['windows'][step%2];sigma=float(rng.uniform(.05,.95));known=1+step%3
   args,target,mask=example(window,sigma,10000+step,known=known,view='side',drop=step%8==0)
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(**args)[0];loss=flow_loss(pred,target,mask)
   assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(parameters,1.0);assert torch.isfinite(gn) and gn>0
   assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
   opt.step();record['optimizer_steps']+=1;history.append(dict(step=step,loss=float(loss.detach()),sigma=sigma,known=known,gradient_norm=float(gn),seconds=time.time()-t))
   write('training-history.json',history);torch.save(adapter_state(model),CASE/'adapter.pt');save()
  record['status']='heldout_after';save();write('heldout-after.json',evaluate());assert base_hash==wh(model,base_only=True);record['base_predictor_unchanged']=True
  candidate=predict_ai('candidate');assert all(torch.equal(candidate[j],cp['items'][i]) for j,i in enumerate(pr['ai_frames']) if i<16)
  new=[t.clone() for t in cp['items']]
  for j,i in enumerate(pr['ai_frames']):
   if i>=16:new[i]=candidate[j].clone()
  assert all(th(new[i])==ai_hashes[i] for i in range(31) if i not in pr['ai_new_frames'])
  torch.save(dict(items=new,timesteps=cp['timesteps'],empty_dims=cp['empty_dims']),CASE/'candidate-latents.pt')
  del model,parameters,opt,pred,loss,args,target,mask,clean,contexts,zero_ref,zero_new;pipeline._unload_model('temporal_3D_denoiser');gc.collect();torch.cuda.empty_cache()
  vae=load_vae();assert vh==wh(vae)
  for i in pr['ai_new_frames']:
   record['status']=f'candidate_shape_{i:02d}';save();extract(vae,new[i][None],f'candidate/{i:04d}.npz')
  assert vh==wh(vae);record['spatial_decoder_unchanged']=True
 record.update(status='completed_needs_visual_review',training_ran=bool(decision.get('run_training')),elapsed_seconds=time.time()-record['started'],peak_gpu_bytes=torch.cuda.max_memory_allocated());save();manifest('manifest.json')
except Exception as exc:
 (CASE/'failure-traceback.txt').write_text(traceback.format_exc());record.update(status='failed',error=str(exc),error_type=type(exc).__name__);save();raise
