"""One dog TokenRig prediction, raw native and original-surface transfer exports.

Run inside the existing SkinTokens environment. Preserve the raw prediction so
an interrupted export resumes without sampling a different rig.
"""
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, '/workspace/SkinTokens')
import demo

OUT = Path(os.environ.get('ANIMAGIC_ABLATION_OUT', '/workspace/animagic/skintokens_goat_ablation'))
SOURCE = OUT/'input.glb'
SEED = int(os.environ.get('ANIMAGIC_ABLATION_SEED', '20260910'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str)+'\n')


def snapshot(asset, name):
    data = {}
    for key in ['vertices', 'faces', 'joints', 'skin', 'parents']:
        if hasattr(asset, key):
            value = getattr(asset, key)
            if torch.is_tensor(value):
                value = value.detach().cpu().numpy()
            if isinstance(value, (list, tuple, np.ndarray)):
                value = np.asarray(value)
                if not value.dtype.hasobject:
                    data[key] = value
    np.savez_compressed(OUT/f'{name}.npz', **data)
    return {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in data.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED); random.seed(SEED)
    checkpoint = Path(demo.MODEL_CKPTS[0])
    metadata = {'seed': SEED, 'source_sha256': digest(SOURCE),
                'upstream_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'upstream_status': subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip(),
                'script_sha256': digest(__file__), 'demo_sha256': digest('/workspace/SkinTokens/demo.py'),
                'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
                'generation': {'top_k': 5, 'top_p': .95, 'temperature': 1., 'repetition_penalty': 2., 'num_beams': 10},
                'versions': {p: importlib.metadata.version(p) for p in ['torch', 'numpy', 'transformers']}}
    dump(OUT/'environment.json', metadata)
    original_post = demo.post_bpy_payload

    def export_variants(asset):
        report = {'environment': metadata, 'variants': {}, 'prediction_count': 1,
                  'raw_snapshot': snapshot(asset, 'prediction_raw')}
        for postprocess in [False]:
            candidate = copy.deepcopy(asset)
            if postprocess:
                started = time.monotonic()
                voxel = candidate.voxel(resolution=196)
                candidate.skin *= demo.voxel_skin(grid=0, grid_coords=voxel.coords, joints=candidate.joints,
                    vertices=candidate.vertices, faces=candidate.faces, mode='square', voxel_size=voxel.voxel_size)
                candidate.normalize_skin()
                report['postprocess_seconds'] = time.monotonic()-started
            kind = 'post' if postprocess else 'raw'
            snapshot(candidate, f'prediction_{kind}')
            for transfer in [False, True]:
                name = f'{kind}_' + ('transfer' if transfer else 'native')
                path = OUT/f'{name}.glb'
                candidate_copy = copy.deepcopy(candidate)
                if transfer:
                    endpoint = 'transfer'
                    payload = dict(source_asset=candidate_copy, target_path=str(SOURCE), export_path=str(path), group_per_vertex=4)
                else:
                    endpoint = 'export'
                    payload = dict(asset=candidate_copy, filepath=str(path), group_per_vertex=4)
                started = time.monotonic()
                if original_post(endpoint, payload) != 'ok':
                    raise RuntimeError(f'{name} export failed')
                report['variants'][name] = {'path': str(path), 'sha256': digest(path),
                                           'postprocess': postprocess, 'transfer': transfer,
                                           'seconds': time.monotonic()-started}
                dump(OUT/'result.json', report)
                print('EXPORTED', name, flush=True)
        report['complete'] = True
        dump(OUT/'result.json', report)

    raw = OUT/'raw_prediction.pt'
    if raw.exists():
        # This pickle was created by this experiment on this trusted workspace.
        export_variants(torch.load(raw, map_location='cpu', weights_only=False))
    else:
        marker = OUT/'prediction_started.json'
        if marker.exists():
            raise RuntimeError('Prior prediction started but no saved prediction exists; do not silently resample.')
        dump(marker, {'seed': SEED, 'started': time.time(), 'source_sha256': digest(SOURCE)})
        def capture(endpoint, payload):
            if endpoint != 'export' or 'asset' not in payload:
                raise RuntimeError('Unexpected prediction export contract')
            asset = payload['asset']
            torch.save(asset, raw)
            export_variants(asset)
            return 'ok'
        demo.post_bpy_payload = capture
        demo.run_rig([SOURCE], use_skeleton=False, use_transfer=False, use_postprocess=False,
                     output_paths=[OUT/'unused.glb'], model_ckpt=str(checkpoint), hf_path=None, **metadata['generation'])


if __name__ == '__main__':
    main()
