"""Repair attachment connectivity using saved prediction and frozen voxels locally."""
import ast
import json
from pathlib import Path

import numpy as np

from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.surface import infer_attachments, surface_weights
from animagic.stages.motion_quality import sha256
from animagic.stages.rig_quality import qualify
from experiments.evaluate_skintokens_seams import patch_skin, top_four, compare_surface

BASE = Path('experiments/out/skintokens_ablation')
SEAMS = Path('experiments/out/skintokens_seam_test')
OUT = Path('experiments/out/goat_surface_repair')


def official_postprocessor():
    # Load only the pinned numerical function and its non-relative imports. The
    # saved voxel arrays avoid Open3D/model/Blender-server imports and GPU work.
    source = SEAMS/'upstream/vertex_group.py'
    expected = json.loads((SEAMS/'result.json').read_text())['source_hashes']['src/data/vertex_group.py']
    if sha256(source) != expected:
        raise ValueError('Saved upstream postprocessor changed')
    tree = ast.parse(source.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.Import) or
             (isinstance(n, ast.ImportFrom) and n.level == 0) or
             (isinstance(n, ast.FunctionDef) and n.name == 'voxel_skin')]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]),str(source),'exec'), namespace)
    return namespace['voxel_skin']


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw = dict(np.load(BASE/'prediction_raw.npz'))
    reference = load_rig(BASE/'raw_transfer/rig_data.npz')
    attachments = infer_attachments(raw['vertices'],raw['faces'],reference.objects,bind_weights=raw['skin'])
    vertices, faces, weights = surface_weights(raw['vertices'],raw['faces'],raw['skin'],attachments)
    np.savez_compressed(OUT/'surface.npz',vertices=vertices,faces=faces,skin=weights,mapping=attachments['mapping'])
    voxels = np.load(SEAMS/'voxels.npz')
    mask = official_postprocessor()(grid=0,grid_coords=voxels['coords'],joints=raw['joints'],
                                   vertices=vertices,faces=faces,mode='square',voxel_size=float(voxels['voxel_size']))
    weights *= mask; weights /= weights.sum(1,keepdims=True)
    skin = weights[attachments['mapping']]
    np.savez_compressed(OUT/'prediction.npz',**{**raw,'skin':skin})
    columns = [int(n.removeprefix('bone_')) for n in reference.bone_names]
    final = top_four(skin)[:,columns]
    patch_skin(BASE/'raw_transfer.glb',OUT/'rigged.glb',reference,final)
    run_script(Settings(),'export_rig_data',input=str(OUT/'rigged.glb'),out=str(OUT/'rig_data.npz'),log_path=OUT/'extract.log')
    front = json.loads(Path('runs/goat-fresh/rig/turnaround/cameras.json').read_text())['front']
    quality = qualify(Settings(),OUT/'rig_data.npz',OUT/'rigged.glb',OUT/'quality',front=front)
    result = {'status':quality['status'],'topology':attachments['report'], 'quality':quality,
              'surface_preservation':compare_surface(BASE/'raw_transfer.glb',OUT/'rigged.glb'),
              'new_predictions':0, 'cloud_calls':0,
              'input_hashes':{str(p):sha256(p) for p in [BASE/'prediction_raw.npz',SEAMS/'voxels.npz',Path('animagic/surface.py')]}}
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('status',quality['status'],'failures',quality['failed_checks'],flush=True)
    print('continuity',json.dumps({k:{a:b for a,b in v.items() if not a.startswith('failed_')} for k,v in quality['checks']['surface_continuity'].items() if k in ['intended','ambiguous']}),flush=True)
    print('limbs',[(g['root'],g['pose_deformation'].get('peak_pct')) for g in quality['limbs']],flush=True)


if __name__ == '__main__':
    main()
