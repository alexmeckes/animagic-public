"""Fixed-latent decoder/precision control; no generation, fitting or tracking."""
from pathlib import Path
import sys, json, hashlib, time, traceback, gc
CASE = Path('/tmp/animagic_turn_hop_decoder_control_retry')
ROOT = Path('/workspace/animagic_actionmesh')
sys.path.insert(0, str(ROOT/'source/third_party/TripoSG'))
record = dict(status='importing', started=time.time(), generation_calls=0,
              optimizer_steps=0, tracking_calls=0, outputs=[])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n, x): (CASE/n).write_text(json.dumps(x, indent=2)+'\n')
def save():
    write('run-record.tmp.json', record)
    (CASE/'run-record.tmp.json').replace(CASE/'run-record.json')
assert not (CASE/'run-record.json').exists()
save()
try:
    import numpy as np
    import torch
    from diso import DiffDMC
    from triposg.models.autoencoders.autoencoder_kl_triposg import TripoSGVAEModel
    from triposg.inference_utils import flash_extract_geometry
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pr = json.loads((CASE/'protocol.json').read_text())
    assert sha(Path(__file__)) == pr['worker_sha256']
    for name, h in pr['input_hashes'].items(): assert sha(CASE/name) == h, name
    for name, h in pr['upstream_hashes'].items(): assert sha(ROOT/'source'/name) == h, name
    record.update(imports_seconds=time.time()-record['started'], gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    (CASE/'meshes').mkdir()
    (CASE/'fields').mkdir()
    import shutil
    seed=json.loads((CASE/'replayseed/run-record.json').read_text())
    assert all(x['passed'] for x in seed['replay'].values())
    for folder in ['meshes','fields']:
        for p in (CASE/'replayseed'/folder).iterdir(): shutil.copy2(p,CASE/folder/p.name)
    record.update(replay=seed['replay'],outputs=seed['outputs'],frozen_weights=seed['frozen_weights'],processors=seed['processors'],reused_replay_extractions=2,preparation_failure='set_topk requires initialized flash_processor even with standard attention')
    # Capture actual processor implementation as additional execution provenance.
    import triposg.models.attention_processor as processors
    (CASE/'attention_processor.py').write_bytes(Path(processors.__file__).read_bytes())
    latents = {n: torch.load(CASE/f'input/{n}.pt', map_location='cpu', weights_only=True) for n in ['temporal','direct']}
    queries = torch.from_numpy(np.load(CASE/'input/probe.npy'))[None]
    def weights(model):
        h=hashlib.sha256()
        for n,t in model.state_dict().items():
            h.update(n.encode()); h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    def store(pair, label, elapsed):
        v, f = np.asarray(pair[0],dtype=np.float32),np.asarray(pair[1],dtype=np.int32)
        assert np.isfinite(v).all() and len(f)>0 and f.min()>=0 and f.max()<len(v)
        out=v[:,[2,0,1]].copy();out[:,0]*=-1
        path=CASE/f'meshes/{label}.npz'
        np.savez_compressed(path,vertices=out,faces=f)
        record['outputs'].append(dict(name=str(path.relative_to(CASE)),sha256=sha(path),seconds=elapsed,vertices=len(v),faces=len(f)))
        save()
        return out,f
    for mode,dtype in [('standard16',torch.float16),('standard32',torch.float32)]:
        model, info = TripoSGVAEModel.from_pretrained(str(ROOT/'source/pretrained_weights/TripoSG/vae'),local_files_only=True,output_loading_info=True)
        assert not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs')
        model=model.to(device='cuda',dtype=dtype).eval().requires_grad_(False)
        model.set_flash_decoder()  # initialize the extraction wrapper's top-k state
        model.set_default_attn_processor()  # the active attention implementation is standard
        before=weights(model)
        record.setdefault('processors',{})[mode]={k:type(v).__name__ for k,v in model.attn_processors.items()}
        for pose,z in latents.items():
            record['status']=mode+'_'+pose;save();z=z.to(device='cuda',dtype=dtype)
            with torch.inference_mode():
                model.decoder.set_topk(False)
                field=model.decode(z,queries.to(device='cuda',dtype=dtype),num_chunks=4096).sample.float().cpu().numpy()
                assert np.isfinite(field).all()
                np.save(CASE/f'fields/{mode}-{pose}.npy',field)
                t=time.time()
                pair=flash_extract_geometry(z,model,bounds=pr['bounds'],octree_depth=9)[0]
                v,f=store(pair,f'{mode}-{pose}',time.time()-t)
                if mode=='flash16':
                    old=np.load(CASE/f'input/{pose}-baseline.npz')
                    control=dict(vertices_exact=bool(np.array_equal(v,old['vertices'])),faces_exact=bool(np.array_equal(f,old['faces'])))
                    control['passed']=all(control.values());record.setdefault('replay',{})[pose]=control;save();assert control['passed']
                if mode=='standard32':
                    record['status']='extraction_'+pose;save();t=time.time()
                    pair=flash_extract_geometry(z,model,bounds=pr['bounds'],octree_depth=7)[0]
                    store(pair,f'adaptive127-{pose}',time.time()-t)
                    # Same final 127^3 lattice, zero level, DiffDMC and upstream
                    # vertex scaling as the depth-7 adaptive control; query all cells.
                    t=time.time();axis=torch.linspace(-1.005,1.005,127,device='cuda',dtype=torch.float32)
                    q=torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),dim=-1).reshape(1,-1,3)
                    model.decoder.set_topk(False)
                    field=model.decode(z,q,num_chunks=8192,to_cpu=True).sample.reshape(127,127,127)
                    assert torch.isfinite(field).all()
                    np.save(CASE/f'fields/dense127-{pose}.npy',field.numpy())
                    dmc=DiffDMC(dtype=torch.float32).cuda()
                    v,f=dmc((-field.cuda()/32).contiguous(),deform=None,return_quads=False,normalize=False)
                    v=v.cpu().numpy()/128*2.01-1.005;f=f.cpu().numpy()[:,::-1]
                    store((v,f),f'dense127-{pose}',time.time()-t)
                    del q,field,dmc,v,f
                    torch.cuda.empty_cache()
        assert before==weights(model)
        record.setdefault('frozen_weights',{})[mode]=before
        del model;gc.collect();torch.cuda.empty_cache()
    record.update(status='completed_needs_visual_review',elapsed_seconds=time.time()-record['started'],peak_gpu_bytes=torch.cuda.max_memory_allocated())
    save()
    files=[p for p in CASE.rglob('*') if p.is_file() and p.name not in ['manifest.json'] and p.relative_to(CASE).parts[0]!='input']
    write('manifest.json',{str(p.relative_to(CASE)):sha(p) for p in files})
except Exception as exc:
    (CASE/'failure-traceback.txt').write_text(traceback.format_exc())
    record.update(status='failed',error=str(exc),error_type=type(exc).__name__);save();raise
