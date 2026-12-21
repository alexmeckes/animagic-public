"""Keep neutral mesh payload, then verify and render actual animated exports."""
import shutil
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.stages.motion_quality import check_export,sha256
from experiments.preserve_salvage_mesh import preserve
from experiments.evaluate_salvage_skintokens import OUT,dump

s=Settings();result={}
for name in ['raw_four','post_four']:
    root=OUT/name;original=root/'animation';out=original/'retained_mesh';out.mkdir(exist_ok=True)
    shutil.copyfile(original/'animated.glb',out/'animated.glb');preserve(root/'rigged.glb',out/'animated.glb')
    q=check_export(s,root/'export_rig_data.npz',{'glb':str(out/'animated.glb')},out/'quality',frames=85,fps=60.,playback='loop',expected=original/'bake.npz',first_frame=0)
    result[name]={'quality':q,'glb_sha256':sha256(out/'animated.glb')}
    dump(OUT/'final_export_report.json',result)
    print(name,q['artifacts']['glb'].get('failed_checks'),q['artifacts']['glb'].get('checks',{}).get('export_roundtrip'),flush=True)
    review=out/'review';review.mkdir(exist_ok=True)
    for view in ['side_high','opposite']:
        run_script(s,'review_animation',input=str(out/'animated.glb'),cache=str(original/'bake.npz'),cameras='experiments/out/salvage_run_pilot/review/cameras.json',view=view,out=str(review/f'{view}.mp4'),floor=0.,first_frame=0,drop_closure=True,fixed_camera=f'experiments/out/salvage_run_pilot/review/{view}.camera.json',log_path=review/f'{view}.log')
        print(name,view,'rendered',flush=True)
    result[name]['preview_sha256']={p.name:sha256(p) for p in review.glob('*.mp4')};dump(OUT/'final_export_report.json',result)
