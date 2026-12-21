"""Frozen-latent baseline replay and rest-shape projection before anchor reuse."""
from pathlib import Path
import sys, json, time, hashlib, traceback
CASE = Path('/tmp/animagic_turn_hop_constrained_continue')
ROOT = Path('/workspace/animagic_actionmesh')
sys.path.insert(0, str(CASE/'scripts'))
record = dict(status='importing_continuation', started=time.time(), stage1_calls=0, anchor_generations=0, continuation=dict(reason='Quota-interrupted worker; reuse validated raw windows', cached_windows=[], new_gpu_windows=[]))
def save():
    temp=CASE/'run-record.tmp.json';temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(CASE/'run-record.json')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def vh(v): return hashlib.sha256(v.copy(order='C').tobytes()).hexdigest()
previous=CASE/'run-record-before-quota.json'
assert not previous.exists()
(CASE/'run-record.json').rename(previous)
save()
try:
    import numpy as np
    import torch, trimesh
    from actionmesh.pipeline import ActionMeshPipeline
    from actionmesh.model.utils.storage import LatentBank, MeshBank
    from actionmesh.io.mesh_io import save_deformation
    from omegaconf import OmegaConf
    from shape_preserving_surface import ShapeFit
    from decoder_shape_guard import ShapeGuard
    protocol = json.loads((CASE/'protocol.json').read_text())
    for name, digest in protocol['upstream_hashes'].items(): assert sha(ROOT/'source/actionmesh'/name)==digest
    for name, digest in protocol['checkpoint_hashes'].items(): assert sha(CASE/'checkpoint'/name)==digest
    for name, digest in protocol['script_hashes'].items(): assert sha(CASE/'scripts'/name)==digest
    record.update(status='loading_decoder', imports_seconds=time.time()-record['started'], gpu=torch.cuda.get_device_name(0)); save()
    pipeline = ActionMeshPipeline(config_name='actionmesh.yaml', config_dir=str(ROOT/'source/actionmesh/configs'), dtype=torch.bfloat16, lazy_loading=True).to('cuda')
    pipeline._load_temporal_vae()
    assert all(getattr(pipeline, n) is None for n in ['image_to_3d_pipe','temporal_3D_denoiser','image_encoder','background_removal'])
    pipeline.cfg.sliding_window_autoencoder=8
    (CASE/'resolved-config.yaml').write_text(OmegaConf.to_yaml(pipeline.cfg, resolve=True))
    cp=torch.load(CASE/'checkpoint/motion-latents.pt', map_location='cpu', weights_only=True)
    lb=LatentBank(items=[t.to('cuda') for t in cp['items']], timesteps=cp['timesteps'], empty_dims=tuple(cp['empty_dims']))
    def th(t): return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    hashes=[th(t) for t in lb.items]; assert hashes==protocol['latent_item_hashes'] and len(hashes)==31
    a=np.load(CASE/'checkpoint/anchor-native.npz'); rest=a['vertices']; faces=a['faces']
    anchor=trimesh.Trimesh(vertices=rest, faces=faces, process=False)
    regions=dict(np.load(CASE/'regions.npz'))
    guard=ShapeGuard(rest, faces, regions, protocol['anchor_gate']['thresholds'])
    solver=ShapeFit(rest, faces, **protocol['parameters'])
    height=float(np.ptp(rest[:,1])) # saved export maps nativeY to Z
    original_decode=pipeline._decode_displacement
    record.update(load_seconds=time.time()-record['started']-record['imports_seconds'], decodes={}, windows=[]); save()
    class AnchorRejected(RuntimeError): pass
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        for branch in ['replay', 'constrained']:
            start=time.time(); window_index=[0]; accepted_edits={vh(anchor.vertices):0.0}
            def wrapped_decode(**kwargs):
                wi=window_index[0]; window_index[0]+=1
                input_mesh=kwargs['anchor_mesh']; ar=guard.measure(input_mesh.vertices)
                correction=accepted_edits.get(vh(input_mesh.vertices), 0.0)
                if branch=='constrained' and (not ar['passes'] or correction>protocol['anchor_gate']['max_edit_p95_over_height']):
                    record['blocked_anchor']=dict(window=wi, geometry=ar, edit_p95_over_height=correction)
                    save(); raise AnchorRejected('Unsafe anchor; no stale-pose substitution')
                folder=CASE/branch/'windows'; folder.mkdir(parents=True, exist_ok=True)
                af=folder/f'{wi:02d}-anchor.npz'
                if af.exists():
                    prior_anchor=np.load(af);assert np.array_equal(prior_anchor['vertices'],input_mesh.vertices)
                    assert np.array_equal(prior_anchor['timesteps'],kwargs['window_timesteps'].cpu().numpy())
                np.savez(af, vertices=input_mesh.vertices, faces=faces, timesteps=kwargs['window_timesteps'].cpu().numpy())
                record.update(status=f'{branch}_window{wi}_decode'); save()
                cached=folder/f'{wi:02d}-raw.npz'
                if branch=='constrained' and wi==0:
                    cached=CASE/'replay/windows/00-raw.npz'
                    old_anchor=np.load(CASE/'replay/windows/00-anchor.npz')
                    assert np.array_equal(old_anchor['vertices'],input_mesh.vertices)
                if cached.exists():
                    prior=np.load(cached)
                    assert np.array_equal(prior['faces'],faces)
                    assert np.array_equal(prior['context_timesteps'],kwargs['window_timesteps'].cpu().numpy())
                    assert np.array_equal(prior['target_alphas'],kwargs['target_alphas'].cpu().numpy())
                    raw=prior['vertices'];assert np.isfinite(raw).all()
                    meshes=[trimesh.Trimesh(vertices=y,faces=faces,process=False) for y in raw]
                    record['continuation']['cached_windows'].append([branch,wi])
                else:
                    meshes=original_decode(**kwargs);raw=np.stack([m.vertices for m in meshes])
                    record['continuation']['new_gpu_windows'].append([branch,wi])
                np.savez(folder/f'{wi:02d}-raw.npz', vertices=raw, faces=faces, target_alphas=kwargs['target_alphas'].cpu().numpy(), context_timesteps=kwargs['window_timesteps'].cpu().numpy())
                row=dict(branch=branch, window=wi, anchor_sha256=vh(input_mesh.vertices), anchor_geometry=ar, anchor_edit_p95_over_height=correction, frames=[])
                if branch=='constrained':
                    for i,m in enumerate(meshes):
                        record.update(status=f'constrained_window{wi}_project{i+1}of{len(meshes)}'); save()
                        y,stats=solver.fit(m.vertices); assert np.isfinite(y).all()
                        delta=np.linalg.norm(y-m.vertices,axis=1)/height
                        m.vertices=y
                        edit=float(np.percentile(delta,95)); accepted_edits[vh(m.vertices)]=edit
                        row['frames'].append(dict(index=i, fit=stats, edit_p95_over_height=edit, edit_max_over_height=float(delta.max()), raw_geometry=guard.measure(raw[i]), projected_geometry=guard.measure(y)))
                np.savez(folder/f'{wi:02d}-returned.npz', vertices=np.stack([m.vertices for m in meshes]), faces=faces)
                record['windows'].append(row); save()
                return meshes
            pipeline._decode_displacement=wrapped_decode
            bank=MeshBank(); bank.update(timesteps=torch.from_numpy(a['timesteps']), meshes=[anchor.copy()])
            blocked=False
            try: pipeline.generate_mesh_animation(latent_bank=lb, mesh_bank=bank)
            except AnchorRejected: blocked=True
            meshes,times=bank.get_ordered(device='cpu')
            out=CASE/branch/'output'; out.mkdir(parents=True,exist_ok=True)
            vp,fp=save_deformation(meshes,path=str(out/'deformations'))
            np.save(out/'timesteps.npy',times.numpy())
            digests={Path(n).name:sha(Path(n)) for n in [vp,fp]}
            if branch=='replay': assert digests==protocol['baseline_output_hashes'], 'Replay mismatch; stop before candidate'
            assert hashes==[th(t) for t in lb.items]
            record['decodes'][branch]=dict(seconds=time.time()-start, hashes=digests, frames=len(meshes), blocked=blocked, latents_unchanged=True)
            save()
    record.update(status='completed_needs_visual_review', elapsed_seconds=time.time()-record['started'], peak_gpu_bytes=torch.cuda.max_memory_allocated());save()
    files=[p for p in CASE.rglob('*') if p.is_file() and p.name not in ['manifest.json','protocol.json'] and 'checkpoint' not in p.relative_to(CASE).parts]
    (CASE/'manifest.json').write_text(json.dumps({str(p.relative_to(CASE)):sha(p) for p in files},indent=2)+'\n')
except Exception as exc:
    (CASE/'failure-traceback.txt').write_text(traceback.format_exc())
    record.update(status='failed',error_type=type(exc).__name__,error=str(exc));save();raise
