"""Four decoder-guided steps using frozen latents and the same surface refiner."""
from pathlib import Path
import sys,json,time,hashlib,traceback
CASE=Path('/tmp/animagic_turn_hop_motion_seed');ROOT=Path('/workspace/animagic_actionmesh')
sys.path.insert(0,str(CASE))
record=dict(status='importing',started=time.time(),stage0_generations=0,stage1_calls=0,stage2_calls=0,frames=[])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save():
 p=CASE/'run-record.tmp.json';p.write_text(json.dumps(record,indent=2)+'\n');p.replace(CASE/'run-record.json')
assert not (CASE/'run-record.json').exists();save()
try:
 import numpy as np,torch,trimesh,inspect
 from actionmesh.model.temporal_autoencoder import ActionMeshAutoencoder
 from actionmesh.preprocessing.mesh_processor import get_mesh_features
 from experiments.motion_seed_surface_tracking import MotionSeedTracker
 def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
 def to_native(v):
  out=v[:,[1,2,0]].copy();out[:,2]*=-1;return out
 def to_export(v):
  out=v[:,[2,0,1]].copy();out[:,0]*=-1;return out
 protocol=json.loads((CASE/'protocol.json').read_text())
 for n,h in protocol['input_hashes'].items():assert sha(CASE/n)==h,(n,'input mismatch')
 for n,h in protocol['script_hashes'].items():assert sha(CASE/n)==h,(n,'script mismatch')
 assert sha(Path(__file__))==protocol['worker_sha256']
 for n,h in protocol['upstream_hashes'].items():assert sha(ROOT/'source/actionmesh'/n)==h,(n,'upstream mismatch')
 upstream=CASE/'upstream';upstream.mkdir()
 for path in [Path(inspect.getfile(ActionMeshAutoencoder)),Path(inspect.getfile(get_mesh_features))]:(upstream/path.name).write_bytes(path.read_bytes())
 record.update(status='loading_temporal_decoder',imports_seconds=time.time()-record['started'],gpu=torch.cuda.get_device_name(0));save()
 weights=ROOT/'source/pretrained_weights/ActionMesh/autoencoder'
 model=ActionMeshAutoencoder.from_pretrained(str(weights),local_files_only=True).to('cuda').eval()
 assert model.prediction_mode=='direct'
 record['model_files']={str(p.relative_to(weights)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in weights.rglob('*') if p.is_file() and p.suffix in ['.json','.safetensors','.bin']}
 cp=torch.load(CASE/'input/motion-latents.pt',map_location='cpu',weights_only=True)
 def th(t):return ah(t.detach().cpu().contiguous().view(torch.uint8).numpy())
 latent_hashes=[th(t) for t in cp['items']];assert latent_hashes==protocol['latent_item_hashes']
 latents=torch.stack(cp['items'][15:31])[None].to('cuda')
 times=torch.as_tensor(cp['timesteps'],dtype=torch.float32,device='cuda')[15:31][None]
 assert times.shape==(1,16) and torch.equal(times[0],torch.arange(15,31,device='cuda',dtype=torch.float32))
 rest=np.load(CASE/'input/rest.npy');faces=np.load(CASE/'input/faces.npy');previous=np.load(CASE/'input/start.npy')
 reference=np.load(CASE/'input/replay-control.npz');assert np.array_equal(to_native(previous),reference['anchor'])
 solver=MotionSeedTracker(rest,faces,**protocol['parameters']);H=float(np.ptp(rest[:,2]))
 record.update(load_seconds=time.time()-record['started']-record['imports_seconds'],status='ready');save()
 out=CASE/'steps';out.mkdir()
 with torch.inference_mode():
  for frame in range(16,20):
   record.update(status=f'decode_frame_{frame}');save();t0=time.time()
   native=to_native(previous);mesh=trimesh.Trimesh(vertices=native,faces=faces,process=False)
   query=get_mesh_features(mesh,with_normals=True)[None].to('cuda')
   source_alpha=torch.tensor([(frame-1-15)/15],dtype=torch.float32,device='cuda')
   target_alpha=torch.tensor([[(frame-15)/15]],dtype=torch.float32,device='cuda')
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
    displacement=model(latent=latents,framestep=times,source_alpha=source_alpha,target_alphas=target_alpha,query=query)
    predicted=model.apply_displacement(vertex=query[...,:3],displacement=displacement)
   raw_native=predicted.float().cpu().numpy()[0,0];seed=to_export(raw_native).astype(np.float32)
   record['stage2_calls']+=1
   if frame==16:
    difference=float(np.max(abs(raw_native-reference['prediction'])))
    control=dict(max_coordinate_error=difference,exact=bool(np.array_equal(raw_native,reference['prediction'])),limit=protocol['decoder_control_max_coordinate_error'],passed=difference<=protocol['decoder_control_max_coordinate_error'])
    (CASE/'decoder-control.json').write_text(json.dumps(control,indent=2)+'\n')
    assert control['passed'],'First-step decoder replay mismatch; stop'
   decode_seconds=time.time()-t0;record.update(status=f'refine_frame_{frame}');save()
   target=np.load(CASE/f'input/spatial-{frame:04d}.npz');y,fit,matches=solver.step(seed,target['vertices'],target['faces']);y=y.astype(np.float32)
   assert np.isfinite(y).all() and np.max(abs(y))<5
   path=out/f'{frame:04d}.npz';np.savez_compressed(path,vertices=y,faces=faces,decoder_seed=seed,previous_vertices=previous,**{k:v for k,v in matches.items() if k!='seed'})
   record['frames'].append(dict(frame=frame,previous_frame=frame-1,previous_output_sha256=ah(previous),output_sha256=ah(y),decoder_seed_sha256=ah(seed),source_alpha=source_alpha.cpu().tolist(),target_alpha=target_alpha.cpu().tolist(),context_frames=list(range(15,31)),decode_seconds=decode_seconds,refine_seconds=time.time()-t0-decode_seconds,fit=fit,sha256=sha(path)))
   previous=y;save()
 assert latent_hashes==[th(t) for t in cp['items']]
 record.update(status='completed_needs_visual_review',latents_unchanged=True,elapsed_seconds=time.time()-record['started'],peak_gpu_bytes=torch.cuda.max_memory_allocated());save()
 files=[p for p in CASE.rglob('*') if p.is_file() and p.name not in ['protocol.json','manifest.json'] and 'input' not in p.relative_to(CASE).parts]
 (CASE/'manifest.json').write_text(json.dumps({str(p.relative_to(CASE)):sha(p) for p in files},indent=2)+'\n')
except Exception as exc:
 (CASE/'failure-traceback.txt').write_text(traceback.format_exc());record.update(status='failed',error_type=type(exc).__name__,error=str(exc));save();raise
