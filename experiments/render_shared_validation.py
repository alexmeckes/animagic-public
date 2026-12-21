"""Render the biped failure case from source and unseen cameras, with native animation as reference."""
from pathlib import Path
import json
import sys
import subprocess

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.stages.export import export_skeletal


def main():
    settings = Settings(preview_size=640)
    src = Path('runs/pear/validate/preset:biped:walk.001_side_high_tracking_pose_seed')
    out = Path('experiments/out/shared_validation/pear_review')
    out.mkdir(parents=True, exist_ok=True)
    cameras = Path('runs/pear/rig/turnaround/cameras.json')
    manifest = {}
    for view in ['side_high','front']:
        folder = out/'truth'/view
        manifest[f'truth/{view}'] = run_script(settings,'render_gt_animation',input='runs/pear/source.glb',
                                              action='preset:biped:walk.001',cameras=str(cameras),view=view,
                                              out_dir=str(folder),seconds=4,fps=24,texture='none',log_path=folder/'render.log')
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(folder/'gt_video.mp4'),'-vf','scale=640:360',
                        '-c:v','libx264','-crf','18',str(folder/'preview.mp4')],check=True)
        for label,filename in [('pass1','ik_pass1.bvh'),('final','ik_cleanup.bvh')]:
            folder = out/label/view
            manifest[f'{label}/{view}'] = export_skeletal(settings,Path('runs/pear/rig/rigged.glb'),src/filename,
                                                         folder,camera_json=cameras,camera_view=view,
                                                         bake_npz=folder/'bake.npz',log_dir=folder/'logs')
        print(view,'rendered',flush=True)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    banner = Image.new('RGBA',(1920,720),(0,0,0,0))
    draw = ImageDraw.Draw(banner)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23)
    small = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',14)
    for row,view in enumerate(['Fitted side view','Unseen front view']):
        for col,label in enumerate(['Native walk','First solve','Refinement + cleanup']):
            x,y = col*640,row*360
            draw.rectangle((x,y,x+639,y+43),fill=(25,30,38,255))
            draw.text((x+12,y+2),label,font=font,fill='white')
            draw.text((x+12,y+27),view,font=small,fill='white')
    banner.save(out/'labels.png')
    cmd = ['ffmpeg','-v','error','-y']
    for view in ['side_high','front']:
        for label in ['truth','pass1','final']:
            cmd += ['-i',str(out/label/view/'preview.mp4')]
    cmd += ['-i',str(out/'labels.png'),'-filter_complex',
            '[0:v][1:v][2:v][3:v][4:v][5:v]xstack=inputs=6:layout=0_0|640_0|1280_0|0_360|640_360|1280_360[grid];[grid][6:v]overlay=0:0[out]',
            '-map','[out]','-an','-c:v','libx264','-crf','18',str(out/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    print(out/'comparison.mp4',flush=True)


if __name__ == '__main__':
    main()
