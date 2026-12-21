"""Export and inspect frozen-motion seam/compression candidates on the deckhand."""
import json,shutil
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export,sha256
from experiments.preserve_salvage_mesh import preserve
from experiments.exp_salvage_seam_compression import OUT,BASE,dump

s=Settings();report={}
for name in ['raw_fit4','seam_top4','seam_fit4']:
    folder=OUT/name;out=folder/'animation';out.mkdir(exist_ok=True);rigpath=folder/'export_rig_data.npz'
    run_script(s,'export_rig_data',input=str(folder/'rigged.glb'),out=str(rigpath),log_path=folder/'extract.log')
    export_skeletal(s,folder/'rigged.glb',BASE/'motion.bvh',out,preview=False,bake_npz=out/'bake.npz',log_dir=out,loop=True)
    kept=out/'retained_mesh';kept.mkdir(exist_ok=True);shutil.copyfile(out/'animated.glb',kept/'animated.glb');preserve(folder/'rigged.glb',kept/'animated.glb')
    q=check_export(s,rigpath,{'glb':str(kept/'animated.glb')},kept/'quality',frames=85,fps=60.,playback='loop',expected=out/'bake.npz',first_frame=0)
    report[name]={'quality':q,'glb_sha256':sha256(kept/'animated.glb')};dump(OUT/'export_report.json',report)
    print(name,q['artifacts']['glb'].get('failed_checks'),q['artifacts']['glb'].get('checks',{}).get('export_roundtrip'),flush=True)
    review=kept/'review';review.mkdir(exist_ok=True)
    for view in ['side_high','opposite']:
        run_script(s,'review_animation',input=str(kept/'animated.glb'),cache=str(out/'bake.npz'),cameras='experiments/out/salvage_run_pilot/review/cameras.json',view=view,out=str(review/f'{view}.mp4'),floor=0.,first_frame=0,drop_closure=True,fixed_camera=f'experiments/out/salvage_run_pilot/review/{view}.camera.json',log_path=review/f'{view}.log')
        print(name,view,'rendered',flush=True)
    report[name]['previews']={p.name:sha256(p) for p in review.glob('*.mp4')};dump(OUT/'export_report.json',report)
