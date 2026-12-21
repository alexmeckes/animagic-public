"""Actual GLB and fixed-motion/held-out pose review for the repaired bindings."""
from pathlib import Path
import json
import shutil
import numpy as np

from animagic import bvh, vcache
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.rig import load_rig
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export, sha256
from experiments.evaluate_skintokens_seams import patch_skin, compare_surface
from experiments.preserve_salvage_mesh import preserve
from experiments.repair_salvage_skin import strain_report
from experiments.repair_salvage_bindings import OUT, SOURCE


def main():
    reference=load_rig(SOURCE/'rig_data.npz');fitted=load_rig(OUT/'fitted.npz')
    patch_skin(SOURCE/'rigged.glb',OUT/'rigged.glb',reference,fitted.weights)
    run_script(Settings(),'export_rig_data',input=str(OUT/'rigged.glb'),out=str(OUT/'rig_data.npz'),log_path=OUT/'extract.log')
    rig=load_rig(OUT/'rig_data.npz');original=load_rig('runs/salvage-pear/rig/rig_data.npz')
    source_motion=Path('experiments/out/salvage_run_pilot/whole_stride/grounded/run.bvh')
    shutil.copy2(source_motion,OUT/'run.bvh')
    export_skeletal(Settings(),OUT/'rigged.glb',OUT/'run.bvh',OUT,preview=False,loop=True,bake_npz=OUT/'bake.npz',log_dir=OUT)
    preserve(OUT/'rigged.glb',OUT/'animated.glb')
    quality=check_export(Settings(),OUT/'rig_data.npz',{'glb':str(OUT/'animated.glb')},OUT/'quality',frames=85,fps=72,playback='loop',expected=OUT/'bake.npz',first_frame=0)
    actual=vcache.load(OUT/'quality/glb_reimport.npz')['verts'][:-1]
    poses=np.load(OUT/'heldout_poses.npz')
    for label,neutral in [('before',SOURCE/'rigged.glb'),('after',OUT/'rigged.glb')]:
        p=OUT/'poses'/label;p.mkdir(parents=True,exist_ok=True)
        bvh.write(build_bvh(rig,poses['R'],poses['t'],24),p/'poses.bvh')
        export_skeletal(Settings(),neutral,p/'poses.bvh',p,preview=False,bake_npz=p/'bake.npz',log_dir=p)
    if (OUT/'challenge_poses.npz').exists():
        challenge=np.load(OUT/'challenge_poses.npz')
        for label,neutral in [('before',SOURCE/'rigged.glb'),('after',OUT/'rigged.glb')]:
            p=OUT/'challenge'/label;p.mkdir(parents=True,exist_ok=True)
            bvh.write(build_bvh(rig,challenge['R'],challenge['t'],24),p/'poses.bvh')
            export_skeletal(Settings(),neutral,p/'poses.bvh',p,preview=False,bake_npz=p/'bake.npz',log_dir=p)
    report={'status':quality['status'],'same_bvh_bytes':sha256(source_motion)==sha256(OUT/'run.bvh'),
        'motion_sha256':sha256(OUT/'run.bvh'),'rig_surface_preservation':compare_surface(SOURCE/'rigged.glb',OUT/'rigged.glb'),
        'animation_surface_preservation':compare_surface(OUT/'rigged.glb',OUT/'animated.glb'),
        'actual_run_strain':strain_report(original,actual),'quality_report':str(quality['report']),
        'skeleton_unchanged':bool(np.array_equal(rig.heads,reference.heads) and np.array_equal(rig.parents,reference.parents)),
        'weight_normalization_max_error':float(np.max(np.abs(rig.weights.sum(1)-1))),
        'max_influences':int((rig.weights>0).sum(1).max()),
        'limitations':['The independently evaluated deeper bends still need deformation review.','Fuller run motion is unchanged, not shortened to improve strain.','No source asset overwrite or universal rigging default promotion.']}
    (OUT/'export_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--source', type=Path, default=SOURCE)
    args=parser.parse_args();OUT=args.out;SOURCE=args.source
    main()
