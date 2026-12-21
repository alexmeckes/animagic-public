"""Decode frozen Stage I latents independently with the original spatial VAE."""
from pathlib import Path
import sys,json,time,hashlib,traceback,gc
CASE=Path('/tmp/animagic_turn_hop_latent_shapes');ROOT=Path('/workspace/animagic_actionmesh')
sys.path.insert(0,str(ROOT/'source/third_party/TripoSG'))
record=dict(status='importing',started=time.time(),stage0_generations=0,stage1_calls=0,stage2_calls=0,frames=[])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save():
 q=CASE/'run-record.tmp.json';q.write_text(json.dumps(record,indent=2)+'\n');q.replace(CASE/'run-record.json')
assert not (CASE/'run-record.json').exists();save()
try:
 import numpy as np
 import torch,trimesh
 from scipy.spatial import cKDTree
 from triposg.models.autoencoders import TripoSGVAEModel
 from triposg.inference_utils import flash_extract_geometry
 import triposg.inference_utils as inference_utils
 from actionmesh.preprocessing.mesh_processor import MeshPostprocessor
 import inspect
 protocol=json.loads((CASE/'protocol.json').read_text())
 for n,h in protocol['checkpoint_hashes'].items():assert sha(CASE/'checkpoint'/n)==h
 assert sha(Path(__file__))==protocol['worker_sha256']
 upstream=CASE/'upstream';upstream.mkdir()
 sources=[Path(inspect.getfile(TripoSGVAEModel)),Path(inspect.getfile(inference_utils)),ROOT/'source/actionmesh/external/triposg.py',ROOT/'source/actionmesh/preprocessing/mesh_processor.py',ROOT/'source/third_party/TripoSG/triposg/pipelines/pipeline_triposg.py']
 for i,p in enumerate(sources):(upstream/f'{i:02d}-{p.name}').write_bytes(p.read_bytes())
 import subprocess
 assert subprocess.check_output(['git','-C',str(ROOT/'source/third_party/TripoSG'),'rev-parse','HEAD'],text=True).strip()==protocol['triposg_commit']
 record.update(status='loading_spatial_vae',imports_seconds=time.time()-record['started'],gpu=torch.cuda.get_device_name(0));save()
 weights=ROOT/'source/pretrained_weights/TripoSG/vae'
 assert weights.is_dir()
 vae=TripoSGVAEModel.from_pretrained(str(weights),local_files_only=True).to(device='cuda',dtype=torch.float16).eval()
 vae.set_flash_decoder()
 record['vae_files']={str(p.relative_to(weights)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in weights.rglob('*') if p.is_file() and p.suffix in ['.json','.safetensors','.bin']}
 cp=torch.load(CASE/'checkpoint/motion-latents.pt',map_location='cpu',weights_only=True)
 def th(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
 hashes=[th(t) for t in cp['items']];assert hashes==protocol['latent_item_hashes'] and len(hashes)==31
 anchor=np.load(CASE/'checkpoint/anchor-native.npz');H=float(np.ptp(anchor['vertices'][:,1]))
 record.update(load_seconds=time.time()-record['started']-record['imports_seconds'],status='decoding');save()
 folder=CASE/'independent';folder.mkdir()
 with torch.inference_mode():
  for i,tensor in enumerate(cp['items']):
   record.update(status=f'decoding_frame_{i:02d}');save();start=time.time()
   latent=tensor[None].to(device='cuda',dtype=torch.float16)
   pair=flash_extract_geometry(latent,vae,bounds=tuple(protocol['bounds']),octree_depth=protocol['octree_depth'])[0]
   assert pair[0] is not None and pair[1] is not None,'No extracted surface'
   v=np.asarray(pair[0],dtype=np.float32);f=np.asarray(pair[1],dtype=np.int32)
   assert v.ndim==2 and v.shape[1]==3 and len(v)>100 and np.isfinite(v).all()
   assert f.ndim==2 and f.shape[1]==3 and f.min()>=0 and f.max()<len(v)
   # Match the recorded native->export axis mapping; no frame-dependent transform.
   exported=v[:,[2,0,1]].copy();exported[:,0]*=-1
   np.savez_compressed(folder/f'{i:04d}.npz',vertices=exported,faces=f)
   row=dict(frame=i,seconds=i/6,decode_seconds=time.time()-start,vertices=len(v),faces=len(f),latent_sha256=hashes[i],input_dtype=str(tensor.dtype),decode_dtype='float16',bounds_native=[v.min(0).tolist(),v.max(0).tolist()],boundary_vertex_fraction=float((abs(v)>=1.0).any(1).mean()),sha256=sha(folder/f'{i:04d}.npz'))
   if i==0:
    cleaned=MeshPostprocessor(face_decimation=40000,floaters_threshold=.02).process_mesh(trimesh.Trimesh(vertices=v,faces=f),seed=44)
    np.savez_compressed(CASE/'opening-processed-native.npz',vertices=cleaned.vertices,faces=cleaned.faces)
    av=anchor['vertices'];pv=cleaned.vertices
    d1=cKDTree(av).query(pv,workers=4)[0]/H;d2=cKDTree(pv).query(av,workers=4)[0]/H
    p95=max(float(np.percentile(d1,95)),float(np.percentile(d2,95)));bounds_delta=float(abs(np.stack([pv.min(0),pv.max(0)])-np.stack([av.min(0),av.max(0)])).max()/H)
    control=dict(symmetric_vertex_nn_p95_over_height=p95,bounds_max_difference_over_height=bounds_delta,faces_identical=bool(np.array_equal(cleaned.faces,anchor['faces'])),vertices_identical=bool(np.array_equal(pv,av)),processed_vertices=len(pv),anchor_vertices=len(av),limits=protocol['opening_control'],passed=p95<=protocol['opening_control']['max_nn_p95_over_height'] and bounds_delta<=protocol['opening_control']['max_bounds_difference_over_height'])
    (CASE/'opening-control.json').write_text(json.dumps(control,indent=2)+'\n')
    assert control['passed'],'Opening decode does not reproduce reference closely enough; stop before interpreting later frames'
   record['frames'].append(row);save();del latent,pair,v,f,exported;gc.collect();torch.cuda.empty_cache()
 assert hashes==[th(t) for t in cp['items']]
 record.update(status='completed_needs_visual_review',elapsed_seconds=time.time()-record['started'],latents_unchanged=True,peak_gpu_bytes=torch.cuda.max_memory_allocated());save()
 files=[p for p in CASE.rglob('*') if p.is_file() and p.name not in ['protocol.json','manifest.json'] and 'checkpoint' not in p.relative_to(CASE).parts]
 (CASE/'manifest.json').write_text(json.dumps({str(p.relative_to(CASE)):sha(p) for p in files},indent=2)+'\n')
except Exception as e:
 (CASE/'failure-traceback.txt').write_text(traceback.format_exc());record.update(status='failed',error_type=type(e).__name__,error=str(e));save();raise
