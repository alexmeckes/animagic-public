"""Export the conditioned stride using the unchanged lined-cuff rig."""
import json
import argparse
import shutil
from pathlib import Path
import numpy as np
from animagic import bvh, vcache
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.rig import load_rig
from animagic.stages.export import export_skeletal
from animagic.stages.cleanup import motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.motion_quality import check_export, evaluate_mesh
from experiments.preserve_salvage_mesh import preserve
from experiments.repair_salvage_skin import strain_report
from experiments.tone_salvage_lining import tone

BASE = Path('experiments/out/salvage_run_pilot')
OUT = BASE / 'conditioned_run'
SKIN = BASE / 'binding_repair/cuff_lined'


def main():
    for name in ['rigged.glb', 'rig_data.npz', 'source_vertex_mapping.npy']:
        shutil.copy2(SKIN / name, OUT / name)
    rig = load_rig(OUT/'rig_data.npz')
    dense = np.load(OUT/'solve_144.npz')
    lowest = motion_vertices(rig, dense['R'], dense['t'])[:, :, 2].min()
    lift = max(0., float(rig.verts_world[:, 2].min()+.00025*rig.diag-lowest))
    motion = np.load(OUT/'solve_72.npz'); rotations=motion['R']; translations=motion['t'].copy()
    translations[:, :, 2] += lift
    bvh.write(build_bvh(rig, np.r_[rotations, rotations[:1]], np.r_[translations, translations[:1]], 72), OUT/'run.bvh')
    (OUT/'ground_alignment.json').write_text(json.dumps({'constant_lift': lift, 'method': 'One constant lift measured on dense motion; no per-frame floor clamping.'}, indent=2)+'\n')
    export_skeletal(Settings(), OUT/'rigged.glb', OUT/'run.bvh', OUT, preview=False,
                    loop=True, bake_npz=OUT/'bake.npz', log_dir=OUT)
    preserve(OUT/'rigged.glb', OUT/'animated.glb')
    tone_result={name:tone(OUT/name) for name in ['rigged.glb','animated.glb']}
    (OUT/'lining_tone_result.json').write_text(json.dumps(tone_result,indent=2)+'\n')
    check_export(Settings(), OUT/'rig_data.npz', {'glb': str(OUT/'animated.glb')}, OUT/'quality',
                 frames=85, fps=72, playback='loop', expected=OUT/'bake.npz', first_frame=0)
    run_script(Settings(), 'bake_vertices', input=str(OUT/'animated.glb'), out=str(OUT/'subframes.npz'),
               start=0, end=168, fps=144, log_path=OUT/'subframes.log')
    rig = load_rig(OUT/'rig_data.npz')
    original = load_rig('runs/salvage-pear/rig/rig_data.npz')
    mapping = np.load(OUT/'source_vertex_mapping.npy')
    result = evaluate_mesh(rig, vcache.load(OUT/'subframes.npz'), playback='loop')
    result['original_region_strain'] = strain_report(original, vcache.load(OUT/'subframes.npz')['verts'][:, mapping])
    (OUT/'subframe_quality.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'failed_checks': result['failed_checks'], 'strain': result['original_region_strain']}, indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args();OUT=args.out
    main()
