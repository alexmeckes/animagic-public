"""One Stage-I stride-8 trial with frozen anchor and exact early-window controls."""
from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

CASE = Path('/tmp/animagic_turn_hop_stage1_overlap')
ROOT = Path('/workspace/animagic_actionmesh')
sys.path.insert(0, str(ROOT / 'source/third_party/TripoSG'))
record = dict(status='importing', started=time.time(), stage0_generations=0,
              stage1_windows=[], stage2_decodes=[], frames=[])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save():
    tmp = CASE / 'run-record.tmp.json'
    tmp.write_text(json.dumps(record, indent=2) + '\n')
    tmp.replace(CASE / 'run-record.json')


assert not (CASE / 'run-record.json').exists(), 'Reconcile; never repeat silently'
save()
try:
    import copy
    import gc
    import numpy as np
    import torch
    import trimesh
    from omegaconf import OmegaConf
    from actionmesh.pipeline import ActionMeshPipeline
    from actionmesh.io.video_input import load_frames
    from actionmesh.io.mesh_io import save_deformation
    from actionmesh.model.utils.storage import LatentBank, MeshBank
    from actionmesh.model.utils.timesteps import chunk_from
    from triposg.models.autoencoders import TripoSGVAEModel
    from triposg.inference_utils import flash_extract_geometry
    from actionmesh.preprocessing.mesh_processor import MeshPostprocessor

    def th(t):
        return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    protocol = json.loads((CASE / 'protocol.json').read_text())
    assert sha(Path(__file__)) == protocol['worker_sha256']
    for name, digest in protocol['input_hashes'].items():
        assert sha(CASE / name) == digest, name
    for name, digest in protocol['upstream_hashes'].items():
        assert sha(ROOT / 'source/actionmesh' / name) == digest, name
    cp = torch.load(CASE / 'checkpoint/motion-latents.pt', map_location='cpu', weights_only=True)
    original_hashes = [th(t) for t in cp['items']]
    assert original_hashes == protocol['latent_item_hashes']
    anchor = np.load(CASE / 'checkpoint/anchor-native.npz')
    record.update(status='loading', imports_seconds=time.time()-record['started'],
                  gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    save()
    # Original model dtypes/autocast; lazy loading changes residency only.
    pipeline = ActionMeshPipeline(config_name='actionmesh.yaml',
        config_dir=str(ROOT / 'source/actionmesh/configs'), dtype=torch.bfloat16,
        lazy_loading=True).to('cuda')
    assert pipeline.cfg.sliding_window_denoiser == 15
    pipeline.cfg.sliding_window_denoiser = 8
    pipeline.cfg.sliding_window_autoencoder = 8  # Same as the frozen original hop.
    assert pipeline.cfg.subsampling_level == 1
    (CASE / 'resolved-config.yaml').write_text(OmegaConf.to_yaml(pipeline.cfg, resolve=True))
    upstream = CASE / 'upstream'
    upstream.mkdir()
    for name in protocol['upstream_hashes']:
        dest = upstream / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / 'source/actionmesh' / name).read_bytes())
    data = load_frames(str(CASE / 'input'), max_frames=31)
    assert data.n_frames == 31 and data.timesteps.tolist() == cp['timesteps']
    pipeline._load_background_removal()
    data.frames = pipeline.background_removal.process_images(data.frames)
    pipeline._unload_model('background_removal')
    data.frames = pipeline.image_process.process_images(data.frames)
    conditioned = CASE / 'conditioned'
    conditioned.mkdir()
    for i, frame in enumerate(data.frames):
        frame.save(conditioned / f'{i:04d}.png')
    pipeline._load_image_encoder()
    with torch.inference_mode():
        context = pipeline.encode_all_frames(data)
    pipeline._unload_model('image_encoder')
    record['context_sha256'] = th(context)
    pipeline._load_temporal_denoiser()
    bank = LatentBank(empty_dims=cp['empty_dims'])
    bank.update(timesteps=data.timesteps[:1], latents=cp['items'][0][None].to('cuda'))
    windows = chunk_from(start=0, total=31, size=16, slide=8)
    assert [w.tolist() for w in windows] == protocol['stage1_windows']
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        for index, window in enumerate(windows):
            record.update(status=f'stage1_window_{index}')
            save()
            t0 = time.time()
            window_input = data.get(window)
            _, mask = bank.get(window_input.timesteps, device='cuda')
            prior = {int(t): th(item) for t, item in zip(bank.timesteps, bank.items)}
            latents = pipeline._denoise_latents(input=window_input, context=context[window],
                latent_bank=bank, seed=44+index)
            bank.update(timesteps=window_input.timesteps, latents=latents)
            assert all(th(bank.items[bank.get_timestep_index(t)]) == h for t, h in prior.items())
            row = dict(index=index, frames=window.tolist(), seed=44+index,
                       conditioned_frames=window[mask.cpu().bool()].tolist(),
                       seconds=time.time()-t0)
            record['stage1_windows'].append(row)
            if index == 0:
                diffs = [float((bank.items[j].cpu()-cp['items'][j]).abs().max()) for j in range(16)]
                control = dict(max_absolute_error=max(diffs), per_frame_error=diffs,
                    exact=all(th(bank.items[j]) == original_hashes[j] for j in range(16)),
                    tolerance=protocol['control_latent_max_abs'],
                    passed=max(diffs) <= protocol['control_latent_max_abs'])
                (CASE / 'stage1-control.json').write_text(json.dumps(control, indent=2)+'\n')
                assert control['passed'], 'Unchanged first-window replay failed; stop before interpreting trial'
            save()
    pipeline._unload_model('temporal_3D_denoiser')
    del context, latents
    new_items = [t.detach().cpu().clone() for t in bank.items]
    new_cp = dict(items=new_items, timesteps=bank.timesteps, empty_dims=bank.empty_dims)
    torch.save(new_cp, CASE / 'candidate-latents.pt')
    record['candidate_latent_hashes'] = [th(t) for t in new_items]
    assert original_hashes == [th(t) for t in cp['items']]
    save()

    # Independently read out shapes first; same float16 VAE/extractor as prior diagnosis.
    record.update(status='loading_spatial_vae')
    save()
    vae = TripoSGVAEModel.from_pretrained(str(ROOT / 'source/pretrained_weights/TripoSG/vae'),
        local_files_only=True).to(device='cuda', dtype=torch.float16).eval()
    vae.set_flash_decoder()
    folder = CASE / 'independent'
    folder.mkdir()
    with torch.inference_mode():
        for i, tensor in enumerate(new_items):
            record.update(status=f'spatial_frame_{i:02d}')
            save()
            t0 = time.time()
            pair = flash_extract_geometry(tensor[None].to('cuda', dtype=torch.float16), vae,
                bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005), octree_depth=9)[0]
            v, f = np.asarray(pair[0], dtype=np.float32), np.asarray(pair[1], dtype=np.int32)
            assert np.isfinite(v).all() and len(f) > 0 and f.min() >= 0 and f.max() < len(v)
            exported = v[:, [2, 0, 1]].copy()
            exported[:, 0] *= -1
            path = folder / f'{i:04d}.npz'
            np.savez_compressed(path, vertices=exported, faces=f)
            if i == 0:
                clean = MeshPostprocessor(face_decimation=40000, floaters_threshold=.02).process_mesh(
                    trimesh.Trimesh(vertices=v, faces=f), seed=44)
                control = dict(vertices_identical=bool(np.array_equal(clean.vertices, anchor['vertices'])),
                               faces_identical=bool(np.array_equal(clean.faces, anchor['faces'])))
                control['passed'] = all(control.values())
                (CASE / 'opening-control.json').write_text(json.dumps(control, indent=2)+'\n')
                assert control['passed'], 'Opening spatial extraction mismatch'
            record['frames'].append(dict(frame=i, sha256=sha(path), seconds=time.time()-t0))
            save()
            del pair, v, f, exported
            gc.collect()
            torch.cuda.empty_cache()
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    # Both frozen and new latents traverse exactly the original stride-8 Stage II.
    pipeline._load_temporal_vae()
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        for name, items in [('baseline_replay', cp['items']), ('candidate', new_items)]:
            record.update(status='stage2_'+name)
            save()
            t0 = time.time()
            lb = LatentBank(empty_dims=cp['empty_dims'])
            lb.update(timesteps=data.timesteps, latents=torch.stack(items).to('cuda'))
            mb = MeshBank()
            mb.update(timesteps=data.timesteps[:1], meshes=[trimesh.Trimesh(
                vertices=anchor['vertices'].copy(), faces=anchor['faces'].copy(), process=False)])
            result = pipeline.generate_mesh_animation(latent_bank=lb, mesh_bank=mb)
            meshes, times = result.get_ordered(device='cpu')
            assert len(meshes) == 31 and times.tolist() == cp['timesteps']
            out = CASE / name
            out.mkdir()
            vp, fp = save_deformation(meshes, path=str(out/'deformations'))
            vertices, faces = np.load(vp), np.load(fp)
            assert np.isfinite(vertices).all()
            if name == 'baseline_replay':
                expected = np.load(CASE/'baseline/deformations_vertices.npy')
                err = float(abs(vertices-expected).max())
                control = dict(max_coordinate_error=err,
                    vertices_exact=bool(np.array_equal(vertices, expected)),
                    faces_exact=bool(np.array_equal(faces, np.load(CASE/'baseline/deformations_faces.npy'))),
                    tolerance=protocol['control_mesh_max_abs'])
                control['passed'] = err <= protocol['control_mesh_max_abs'] and control['faces_exact']
                (CASE/'stage2-control.json').write_text(json.dumps(control, indent=2)+'\n')
                assert control['passed'], 'Unchanged decoder replay failed'
            record['stage2_decodes'].append(dict(name=name, seconds=time.time()-t0, shape=list(vertices.shape)))
            save()
    assert original_hashes == [th(t) for t in cp['items']]
    record.update(status='completed_needs_visual_review', elapsed_seconds=time.time()-record['started'],
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(), original_latents_unchanged=True)
    save()
    files = [p for p in CASE.rglob('*') if p.is_file() and p.name not in ['protocol.json', 'manifest.json']
             and p.relative_to(CASE).parts[0] not in ['input', 'checkpoint', 'baseline']]
    (CASE/'manifest.json').write_text(json.dumps({str(p.relative_to(CASE)): sha(p) for p in files}, indent=2)+'\n')
except Exception as exc:
    (CASE/'failure-traceback.txt').write_text(traceback.format_exc())
    record.update(status='failed', error_type=type(exc).__name__, error=str(exc))
    save()
    raise
