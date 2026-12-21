"""One fail-closed clean-pose conditioning trial; preserve original topology."""
from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

CASE = Path(__file__).resolve().parent
ROOT = Path('/workspace/animagic_actionmesh')
sys.path.insert(0, str(ROOT/'source/third_party/TripoSG'))
record = dict(status='importing', started=time.time(), stage0_calls=0, encoder_calls=0,
              stage1_windows=[], stage2_decodes=[], frames=[])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name, value):
    (CASE/name).write_text(json.dumps(value, indent=2)+'\n')


def save():
    write('run-record.tmp.json', record)
    (CASE/'run-record.tmp.json').replace(CASE/'run-record.json')


assert not (CASE/'run-record.json').exists(), 'Reconcile before any retry'
save()
try:
    import gc
    import types
    import numpy as np
    import torch
    import trimesh
    from omegaconf import OmegaConf
    from actionmesh.pipeline import ActionMeshPipeline
    from actionmesh.io.video_input import load_frames
    from actionmesh.io.mesh_io import save_deformation
    from actionmesh.model.utils.storage import LatentBank, MeshBank
    from triposg.models.autoencoders import TripoSGVAEModel
    from triposg.inference_utils import flash_extract_geometry
    from turn_hop_pose_anchor_geometry import roundtrip_metrics

    def th(t):
        return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    def extract(vae, tensor, path):
        with torch.inference_mode():
            pair = flash_extract_geometry(tensor.to('cuda', dtype=torch.float16), vae,
                bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005), octree_depth=9)[0]
        v, f = np.asarray(pair[0], dtype=np.float32), np.asarray(pair[1], dtype=np.int32)
        assert np.isfinite(v).all() and len(f)>0 and f.min()>=0 and f.max()<len(v)
        exported = v[:, [2, 0, 1]].copy()
        exported[:, 0] *= -1
        np.savez_compressed(path, vertices=exported, faces=f)
        return exported, f

    pr = json.loads((CASE/'protocol.json').read_text())
    assert sha(Path(__file__))==pr['worker_sha256']
    for name, digest in pr['input_hashes'].items():
        assert sha(CASE/name)==digest, name
    for name, digest in pr['upstream_hashes'].items():
        assert sha(ROOT/'source'/name)==digest, name
    cp = torch.load(CASE/'checkpoint/motion-latents.pt', map_location='cpu', weights_only=True)
    original_hashes = [th(t) for t in cp['items']]
    record.update(status='loading_encoder', imports_seconds=time.time()-record['started'],
                  gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    save()
    if pr.get('reuse_preflight'):
        encoded = torch.load(CASE/'resume/encoded17.pt', map_location='cpu', weights_only=True)
        gate = json.loads((CASE/'resume/anchor-gate.json').read_text())
        assert encoded.shape==(1, 2048, 64) and torch.isfinite(encoded).all() and gate['passed']
        assert json.loads((CASE/'resume/stage1-control.json').read_text())['max_absolute_error']==0
        record['reused_preflight_and_replay'] = True
        record['anchor_gate_passed'] = True
        for name in ['encoded17.pt','anchor-gate.json','roundtrip17.npz','vae-loading.json','stage1-control.json']:
            (CASE/name).write_bytes((CASE/'resume'/name).read_bytes())
        save()
    else:
        vae, info = TripoSGVAEModel.from_pretrained(str(ROOT/'source/pretrained_weights/TripoSG/vae'),
            local_files_only=True, output_loading_info=True)
        write('vae-loading.json', info)
        assert not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs'), 'Missing or incompatible VAE weights'
        vae = vae.to(device='cuda', dtype=torch.float16).eval()
        vae.set_flash_decoder()
        inputs = np.load(CASE/'checkpoint/encoder-input.npz')
        indices = torch.as_tensor(inputs['query_indices'], device='cuda', dtype=torch.long)

        def sampled_features(self, x, num_tokens=2048, seed=None):
            assert num_tokens==2048 and x.shape==(1, 32768, 6)
            return x[:, indices]

        vae._sample_features = types.MethodType(sampled_features, vae)
        record['status'] = 'encoding_aligned_pose'
        save()
        with torch.inference_mode():
            posterior = vae.encode(torch.from_numpy(inputs['features'])[None].to('cuda', dtype=torch.float16),
                                   num_tokens=2048, seed=44).latent_dist
            encoded = posterior.mean.detach().cpu()
        assert encoded.shape==(1, 2048, 64) and torch.isfinite(encoded).all()
        record['encoder_calls'] = 1
        torch.save(encoded, CASE/'encoded17.pt')
        v, f = extract(vae, encoded, CASE/'roundtrip17.npz')
        target = np.load(CASE/'aligned17.npz')
        gate = roundtrip_metrics(target['vertices'], target['faces'], v, f, pr['height'], pr['roundtrip_limits'])
        write('anchor-gate.json', gate)
        record['anchor_gate_passed'] = gate['passed']
        del posterior, vae, v, f
        gc.collect()
        torch.cuda.empty_cache()
        save()
    if gate['passed']:
        record['status'] = 'loading_motion_models'
        save()
        pipeline = ActionMeshPipeline(config_name='actionmesh.yaml', config_dir=str(ROOT/'source/actionmesh/configs'),
                                      dtype=torch.bfloat16, lazy_loading=True).to('cuda')
        pipeline.cfg.sliding_window_denoiser = 8
        pipeline.cfg.sliding_window_autoencoder = 8
        (CASE/'resolved-config.yaml').write_text(OmegaConf.to_yaml(pipeline.cfg, resolve=True))
        data = load_frames(str(CASE/'input'), max_frames=31)
        assert data.n_frames==31 and data.timesteps.tolist()==cp['timesteps']
        pipeline._load_background_removal()
        data.frames = pipeline.background_removal.process_images(data.frames)
        pipeline._unload_model('background_removal')
        data.frames = pipeline.image_process.process_images(data.frames)
        pipeline._load_image_encoder()
        with torch.inference_mode():
            context = pipeline.encode_all_frames(data)
        pipeline._unload_model('image_encoder')
        record['context_sha256'] = th(context)
        assert record['context_sha256']==pr['context_sha256'], 'Image context drift'
        pipeline._load_temporal_denoiser()
        windows = [torch.tensor(w, device='cpu') for w in pr['stage1_windows']]
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for variant in (['candidate'] if pr.get('reuse_preflight') else ['baseline_replay', 'candidate']):
                bank = LatentBank(empty_dims=cp['empty_dims'])
                bank.update(timesteps=data.timesteps[:16], latents=torch.stack(cp['items'][:16]).to('cuda'))
                if variant=='candidate':
                    bank.update(timesteps=data.timesteps[17:18], latents=encoded.to('cuda', dtype=torch.float32))
                for index, window in enumerate(windows):
                    if variant=='baseline_replay' and index>0:
                        break
                    record['status'] = f'stage1_{variant}_{index}'
                    save()
                    t0 = time.time()
                    wi = data.get(window)
                    _, mask = bank.get(wi.timesteps, device='cuda')
                    prior = {t:th(item) for t,item in zip(bank.timesteps,bank.items)}
                    latents = pipeline._denoise_latents(input=wi, context=context[window], latent_bank=bank, seed=45+index)
                    bank.update(timesteps=wi.timesteps, latents=latents)
                    assert all(th(bank.items[bank.get_timestep_index(t)])==h for t,h in prior.items())
                    if variant=='candidate':
                        order = sorted(range(len(bank.timesteps)), key=lambda j:bank.timesteps[j])
                        torch.save(dict(items=[bank.items[j].detach().cpu().clone() for j in order],
                            timesteps=[bank.timesteps[j] for j in order], empty_dims=bank.empty_dims),
                            CASE/f'candidate-window-{index}.pt')
                    record['stage1_windows'].append(dict(variant=variant, index=index, frames=window.tolist(), seed=45+index,
                        conditioned_frames=window[mask.cpu().bool()].tolist(), seconds=time.time()-t0))
                    if variant=='baseline_replay':
                        tensors, times = bank.get_ordered()
                        errors = [float((tensors[i].cpu()-cp['items'][i]).abs().max()) for i in range(24)]
                        control = dict(max_absolute_error=max(errors), values_exact=all(torch.equal(tensors[i].cpu(), cp['items'][i]) for i in range(24)),
                                       bytes_and_dtype_exact=all(th(tensors[i])==original_hashes[i] for i in range(24)),
                                       passed=max(errors)<=1e-5, tolerance=1e-5)
                        write('stage1-control.json', control)
                        assert control['passed'], 'Baseline StageI replay mismatch'
                    save()
        pipeline._unload_model('temporal_3D_denoiser')
        del context, latents
        ordered, times = bank.get_ordered()
        assert times.tolist()==cp['timesteps']
        new_items = [t.detach().cpu().clone() for t in ordered]
        # Stacking mixed half/float checkpoint items promotes the opening to
        # float32 without changing its values. Validate values, then restore
        # frozen items verbatim so both their original dtype and hash survive.
        assert all(torch.equal(new_items[i], cp['items'][i]) for i in range(16))
        new_items[:16] = [t.clone() for t in cp['items'][:16]]
        assert all(th(new_items[i])==original_hashes[i] for i in range(16))
        assert torch.equal(new_items[17], encoded[0].float())
        torch.save(dict(items=new_items, timesteps=times.tolist(), empty_dims=cp['empty_dims']), CASE/'candidate-latents.pt')
        record['known_latents_preserved'] = True
        record['candidate_latent_hashes'] = [th(t) for t in new_items]
        save()
        vae = TripoSGVAEModel.from_pretrained(str(ROOT/'source/pretrained_weights/TripoSG/vae'), local_files_only=True).to('cuda', dtype=torch.float16).eval()
        vae.set_flash_decoder()
        (CASE/'independent').mkdir()
        for i in range(16, 31):
            record['status'] = f'spatial_frame_{i}'
            save()
            t0 = time.time()
            path = CASE/f'independent/{i:04d}.npz'
            extract(vae, new_items[i][None], path)
            record['frames'].append(dict(frame=i, sha256=sha(path), seconds=time.time()-t0))
            save()
            gc.collect()
            torch.cuda.empty_cache()
        del vae
        gc.collect()
        torch.cuda.empty_cache()
        anchor = np.load(CASE/'checkpoint/anchor-native.npz')
        pipeline._load_temporal_vae()
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for name, items in [('baseline_replay', cp['items']), ('candidate', new_items)]:
                record['status'] = 'stage2_'+name
                save()
                t0 = time.time()
                lb = LatentBank(empty_dims=cp['empty_dims'])
                lb.update(timesteps=data.timesteps, latents=torch.stack(items).to('cuda'))
                mb = MeshBank()
                mb.update(timesteps=data.timesteps[:1], meshes=[trimesh.Trimesh(vertices=anchor['vertices'].copy(), faces=anchor['faces'].copy(), process=False)])
                result = pipeline.generate_mesh_animation(latent_bank=lb, mesh_bank=mb)
                meshes, times = result.get_ordered(device='cpu')
                assert len(meshes)==31 and times.tolist()==cp['timesteps']
                out = CASE/name
                out.mkdir()
                vp, fp = save_deformation(meshes, path=str(out/'deformations'))
                vertices, faces = np.load(vp), np.load(fp)
                assert np.isfinite(vertices).all()
                if name=='baseline_replay':
                    expected = np.load(CASE/'baseline/deformations_vertices.npy')
                    error = float(abs(vertices-expected).max())
                    control = dict(max_coordinate_error=error, vertices_exact=bool(np.array_equal(vertices,expected)),
                        faces_exact=bool(np.array_equal(faces,np.load(CASE/'baseline/deformations_faces.npy'))), tolerance=1e-5)
                    control['passed'] = error<=1e-5 and control['faces_exact']
                    write('stage2-control.json', control)
                    assert control['passed'], 'Baseline StageII replay mismatch'
                record['stage2_decodes'].append(dict(name=name, seconds=time.time()-t0, shape=list(vertices.shape)))
                save()
    assert original_hashes==[th(t) for t in cp['items']]
    record.update(status='completed_needs_visual_review', elapsed_seconds=time.time()-record['started'],
        result='candidate_generated' if gate['passed'] else 'stopped_at_anchor_roundtrip',
        peak_gpu_bytes=torch.cuda.max_memory_allocated(), original_latents_unchanged=True)
    save()
    files = [p for p in CASE.rglob('*') if p.is_file() and p.name not in ['protocol.json','manifest.json']
             and p.relative_to(CASE).parts[0] not in ['input','checkpoint','baseline','resume']]
    write('manifest.json', {str(p.relative_to(CASE)):sha(p) for p in files})
except Exception as exc:
    (CASE/'failure-traceback.txt').write_text(traceback.format_exc())
    record.update(status='failed', error_type=type(exc).__name__, error=str(exc))
    save()
    raise
