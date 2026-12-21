"""Export/reimport two fixed-motion textured candidates; no new GPU work."""
from pathlib import Path
import json
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export, sha256
from experiments.evaluate_salvage_skintokens import OUT, dump


def main():
    s=Settings();report={}
    for name in ['raw_four','post_four']:
        folder=OUT/name;rigpath=folder/'export_rig_data.npz';out=folder/'animation'
        run_script(s,'export_rig_data',input=str(folder/'rigged.glb'),out=str(rigpath),log_path=folder/'extract.log')
        export_skeletal(s,folder/'rigged.glb',OUT/'motion.bvh',out,preview=False,bake_npz=out/'bake.npz',log_dir=out,loop=True)
        quality=check_export(s,rigpath,{'glb':str(out/'animated.glb')},out/'quality',frames=85,fps=60.,playback='loop',expected=out/'bake.npz',first_frame=0)
        report[name]={'glb_sha256':sha256(out/'animated.glb'),'quality':quality}
        dump(OUT/'export_report.json',report);print(name,quality,flush=True)
        review=out/'review';review.mkdir(exist_ok=True)
        for view in ['side_high','opposite']:
            run_script(s,'review_animation',input=str(out/'animated.glb'),cache=str(out/'bake.npz'),cameras='experiments/out/salvage_run_pilot/review/cameras.json',view=view,
                       out=str(review/(view+'.mp4')),floor=0.,first_frame=0,drop_closure=True,
                       fixed_camera='experiments/out/salvage_run_pilot/review/'+view+'.camera.json',log_path=review/(view+'.log'))
            print(name,'rendered',view,flush=True)
    dump(OUT/'export_report.json',report)

if __name__=='__main__':main()
