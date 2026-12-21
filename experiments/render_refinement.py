"""Export truth, old refinement, and corrected refinement from two fixed cameras."""
from pathlib import Path
import json
import sys
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.stages.export import export_skeletal


def main():
    settings = Settings(preview_size=640)
    root = Path('experiments/out/refinement_review')
    root.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for action in ['walk','run']:
        paths = {'truth':None,
                 'previous':Path(f'experiments/out/refinement/{action}/both_cleaned_inplace.bvh'),
                 'corrected':Path(f'experiments/out/refinement_fixed/{action}/both_cleaned_inplace.bvh')}
        for variant,path in paths.items():
            for view in ['side_high','front']:
                key=f'{action}/{variant}/{view}'
                out=root/key
                if variant=='truth':
                    result=run_script(settings,'render_gt_animation',input='runs/fox/source.glb',
                                      action=action,cameras='runs/fox/rig/turnaround/cameras.json',view=view,
                                      out_dir=str(out),seconds=4,fps=24,texture='none',log_path=out/'logs/render.log')
                    subprocess.run(['ffmpeg','-v','error','-y','-i',str(out/'gt_video.mp4'),'-vf','scale=640:360',
                                    '-c:v','libx264','-crf','18',str(out/'preview.mp4')],check=True)
                else:
                    result=export_skeletal(settings,Path('runs/fox/rig/rigged.glb'),path,out,
                                           bake_npz=out/'bake.npz',camera_json=Path('runs/fox/rig/turnaround/cameras.json'),
                                           camera_view=view,log_dir=out/'logs')
                    if result['mapped_bones']!=result['total_bones'] or result['unmapped_bones']:
                        raise RuntimeError(f'Incomplete rig mapping: {key}')
                manifest[key]=result
                (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
                print(key, 'exported',flush=True)


if __name__=='__main__':
    main()
