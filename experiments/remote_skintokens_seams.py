"""Postprocess saved arrays only. No model, prediction, or Blender server."""
import hashlib
import os
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, '/workspace/SkinTokens')
from src.rig_package.info.asset import Asset
from src.data.vertex_group import voxel_skin

OUT = Path(os.environ.get('ANIMAGIC_SEAMS_OUT', '/workspace/animagic/skintokens_goat_seams'))
BASE = Path(os.environ.get('ANIMAGIC_SEAMS_BASE', '/workspace/animagic/skintokens_goat_ablation'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    raw = dict(np.load(BASE/'prediction_raw.npz'))
    welded = dict(np.load(OUT/'surface.npz'))
    # Freeze voxel coordinates as well as joint positions across the two runs.
    # Welding changes graph connectivity, not the triangles used for voxels.
    asset = Asset(vertices=raw['vertices'], faces=raw['faces'])
    voxel = asset.voxel(resolution=196)
    np.savez_compressed(OUT/'voxels.npz', coords=voxel.coords, voxel_size=voxel.voxel_size)
    result = {'new_predictions': 0, 'voxel_resolution': 196,
              'raw_sha256': digest(BASE/'prediction_raw.npz'),
              'surface_sha256': digest(OUT/'surface.npz'),
              'upstream_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'upstream_status': subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip(),
              'source_hashes': {p: digest(p) for p in ['src/data/vertex_group.py', 'src/rig_package/info/asset.py']},
              'variants': {}}
    for name, data in [('control', raw), ('seam', welded)]:
        started = time.monotonic()
        mask = voxel_skin(grid=0, grid_coords=voxel.coords, joints=raw['joints'],
                          vertices=data['vertices'], faces=data['faces'], mode='square', voxel_size=voxel.voxel_size)
        weights = data['skin'] * mask
        weights /= np.maximum(weights.sum(1, keepdims=True), 1e-8)
        if name == 'seam':
            weights = weights[welded['render_to_surface']]
        if not np.isfinite(weights).all() or not np.allclose(weights.sum(1), 1):
            raise ValueError('Invalid postprocessed weights')
        np.savez_compressed(OUT/f'prediction_{name}.npz', **{**raw, 'skin': weights})
        result['variants'][name] = {'seconds': time.monotonic()-started,
                                    'sha256': digest(OUT/f'prediction_{name}.npz')}
        print(name, result['variants'][name], flush=True)
    old = np.load(BASE/'prediction_post.npz')['skin']
    control = np.load(OUT/'prediction_control.npz')['skin']
    result['control_vs_saved_post_max_weight_difference'] = float(np.abs(old-control).max())
    result['complete'] = True
    (OUT/'result.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
