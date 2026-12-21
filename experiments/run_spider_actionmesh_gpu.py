"""One fresh spider recovery with standard frozen weights and retained latent checkpoint."""
from pathlib import Path
import copy, hashlib, json, os, time, traceback
print('Worker imports starting', flush=True)
import numpy as np
import torch
from omegaconf import OmegaConf
from actionmesh.pipeline import ActionMeshPipeline
from actionmesh.io.video_input import load_frames
from actionmesh.io.mesh_io import save_deformation
from actionmesh.model.utils.timesteps import chunk_from
ROOT=Path('/workspace/animagic_actionmesh')
CASE=Path(os.environ.get('ANIMAGIC_SPIDER_REMOTE_CASE','/tmp/animagic_spider_walk'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(): (CASE/'run-record.json').write_text(json.dumps(record,indent=2)+'\n')
def tensor_hash(t): return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
assert not (CASE/'run-record.json').exists(), 'Do not silently repeat inference'
record=dict(status='loading',started=time.time(),seed=44,frames=31,fps=6,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,input_hashes={p.name:sha(p) for p in sorted((CASE/'input').glob('*.png'))},decodes={})
save()
try:
    protocol=json.loads((CASE/'protocol.json').read_text())
    assert sha(Path(__file__))==protocol['worker_sha256']
    assert record['input_hashes']==protocol['input_hashes']
    assert sha(ROOT/'source/actionmesh/pipeline.py')==protocol['pipeline_sha256'], 'Installed pipeline changed; inspect before running'
    upstream=CASE/'upstream';upstream.mkdir()
    for rel in ['pipeline.py','configs/actionmesh.yaml','model/utils/storage.py','model/utils/timesteps.py','io/mesh_io.py']:
        dst=upstream/rel;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/'source/actionmesh'/rel).read_bytes())
    pipeline=ActionMeshPipeline(config_name='actionmesh.yaml',config_dir=str(ROOT/'source/actionmesh/configs'),dtype=torch.bfloat16,lazy_loading=True).to('cuda')
    assert pipeline.cfg.sliding_window_denoiser==15 and pipeline.cfg.sliding_window_autoencoder==15 and pipeline.cfg.subsampling_level==1
    (CASE/'resolved-config.yaml').write_text(OmegaConf.to_yaml(pipeline.cfg,resolve=True))
    original_encode=pipeline.encode_all_frames
    def save_conditioned(data):
        folder=CASE/'conditioned';folder.mkdir()
        for i,image in enumerate(data.frames):image.save(folder/f'{i:04d}.png')
        return original_encode(data)
    pipeline.encode_all_frames=save_conditioned
    original_decode=pipeline.generate_mesh_animation
    def paired_decode(latent_bank, mesh_bank, **kwargs):
        record.update(status='checkpointing');save()
        checkpoint=CASE/'checkpoint';checkpoint.mkdir()
        latents,times=latent_bank.get_ordered()
        hashes=[tensor_hash(t) for t in latent_bank.items]
        torch.save(dict(items=[t.detach().cpu().clone() for t in latent_bank.items],timesteps=list(latent_bank.timesteps),empty_dims=latent_bank.empty_dims),checkpoint/'motion-latents.pt')
        anchors,anchor_times=mesh_bank.get_ordered(device='cpu');assert len(anchors)==1
        np.savez(checkpoint/'anchor-native.npz',vertices=anchors[0].vertices,faces=anchors[0].faces,timesteps=anchor_times.numpy())
        frozen_bank=copy.deepcopy(mesh_bank)
        record['checkpoint']=dict(latent_shape=list(latents.shape),latent_item_hashes=hashes,timesteps=list(latent_bank.timesteps),anchor_sha256=sha(checkpoint/'anchor-native.npz'),latents_sha256=sha(checkpoint/'motion-latents.pt'))
        default_bank=None
        for name,stride in [('baseline',15)]:
            record.update(status='decoding_'+name);save();started=time.time()
            pipeline.cfg.sliding_window_autoencoder=stride
            windows=chunk_from(start=pipeline.cfg.anchor_idx,total=latent_bank.n_timesteps,size=pipeline.cfg.model.temporal_3D_vae.temporal_context_size,slide=stride)
            bank=original_decode(latent_bank=latent_bank,mesh_bank=copy.deepcopy(frozen_bank),**kwargs)
            assert hashes==[tensor_hash(t) for t in latent_bank.items], 'Decoder mutated latents'
            meshes,ts=bank.get_ordered(device='cpu');assert len(meshes)==31
            out=CASE/'output';out.mkdir(parents=True)
            vp,fp=save_deformation(meshes,path=str(out/'deformations'))
            v=np.load(vp);f=np.load(fp);assert len(v)==31 and np.isfinite(v).all()
            record['decodes'][name]=dict(stride=stride,windows=[w.tolist() for w in windows],seconds=time.time()-started,vertices_shape=list(v.shape),faces_shape=list(f.shape),latents_unchanged=True,hashes={Path(p).name:sha(Path(p)) for p in [vp,fp]});save()
            if name=='baseline':default_bank=bank
        pipeline.cfg.sliding_window_autoencoder=15
        return default_bank
    pipeline.generate_mesh_animation=paired_decode
    data=load_frames(str(CASE/'input'),max_frames=31);assert data.n_frames==31
    record.update(status='generating_anchor_and_motion_once',load_seconds=time.time()-record['started']);save()
    with torch.inference_mode(): pipeline(input=data,seed=44)
    record.update(status='completed_needs_visual_review',elapsed_seconds=time.time()-record['started'],peak_gpu_bytes=torch.cuda.max_memory_allocated());save()
    files=[p for p in CASE.rglob('*') if p.is_file() and 'input' not in p.relative_to(CASE).parts and p.name not in ['manifest.json','protocol.json']]
    (CASE/'manifest.json').write_text(json.dumps({str(p.relative_to(CASE)):sha(p) for p in files},indent=2)+'\n')
except Exception as exc:
    (CASE/'failure-traceback.txt').write_text(traceback.format_exc())
    record.update(status='failed',error_type=type(exc).__name__,error=str(exc));save();raise
