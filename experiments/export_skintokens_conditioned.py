"""Actual exports for existing/learned binding on the same conditioned skeleton."""
import shutil
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export, sha256
from experiments.preserve_salvage_mesh import preserve
from experiments.evaluate_skintokens_conditioned import OUT, dump


def export_one(name):
    s = Settings(); folder = OUT/name; out = folder/'animation'
    out.mkdir(exist_ok=True); rigpath = folder/'export_rig_data.npz'
    run_script(s, 'export_rig_data', input=str(folder/'rigged.glb'), out=str(rigpath), log_path=folder/'extract.log')
    export_skeletal(s, folder/'rigged.glb', OUT/'motion.bvh', out, preview=False, bake_npz=out/'bake.npz', log_dir=out, loop=True)
    kept = out/'retained_mesh'; kept.mkdir(exist_ok=True)
    shutil.copyfile(out/'animated.glb', kept/'animated.glb')
    preserve(folder/'rigged.glb', kept/'animated.glb')
    q = check_export(s, rigpath, {'glb': str(kept/'animated.glb')}, kept/'quality', frames=85, fps=60., playback='loop', expected=out/'bake.npz', first_frame=0)
    report = {'quality': q, 'glb_sha256': sha256(kept/'animated.glb'), 'status': 'needs_review'}
    dump(folder/'export_report.json', report)
    review = kept/'review'; review.mkdir(exist_ok=True)
    for view in ['side_high', 'opposite']:
        run_script(s, 'review_animation', input=str(kept/'animated.glb'), cache=str(out/'bake.npz'), cameras='experiments/out/salvage_run_pilot/review/cameras.json', view=view, out=str(review/f'{view}.mp4'), floor=0., first_frame=0, drop_closure=True, fixed_camera=f'experiments/out/salvage_run_pilot/review/{view}.camera.json', log_path=review/f'{view}.log')
        print(view, 'rendered', flush=True)
    report['previews'] = {str(p): sha256(p) for p in review.glob('*.mp4')}
    dump(folder/'export_report.json', report)


if __name__ == '__main__':
    for name in ['existing_top4', 'conditioned_top4']:
        export_one(name)
