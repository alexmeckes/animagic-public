"""Fixed-camera visual review of the authored animation and named pose checks."""
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from animagic import bvh
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from experiments.author_salvage_run import OUT


def render(path,cache,view,destination,extra=()):
    cameras=Path('experiments/out/salvage_run_pilot/review')
    cmd=[str(Settings().blender_bin),'-b','--factory-startup','--python','experiments/blender_review_export.py','--',
        '--input',str(path),'--cache',str(cache),'--cameras',str(cameras/'cameras.json'),'--view',view,
        '--fixed-camera',str(cameras/f'{view}.camera.json'),'--out',str(destination),'--floor=0',*extra]
    with destination.with_suffix('.log').open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)


def main(out_dir=OUT):
    OUT=Path(out_dir)
    review=OUT/'review';review.mkdir(exist_ok=True)
    for view in ['front','side_high','opposite']:
        render(OUT/'animated.glb',OUT/'quality/glb_reimport.npz',view,review/f'{view}_cycle.mp4',['--first-frame','0','--drop-closure'])
        subprocess.run(['ffmpeg','-v','error','-y','-stream_loop','7','-i',str(review/f'{view}_cycle.mp4'),'-c','copy',str(review/f'{view}.mp4')],check=True)
        print('Rendered',view,flush=True)
    labels=Image.new('RGBA',(1024,648),(0,0,0,0));d=ImageDraw.Draw(labels);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    for i,label in enumerate(['Previous repaired reconstruction','New authored run / front','New authored run / side','New authored run / opposite side']):
        x,y=i%2*512,i//2*324;d.rectangle((x,y,x+511,y+35),fill='#19202a');d.text((x+12,y+7),label,fill='white',font=font)
    labels.save(review/'labels.png')
    cmd=['ffmpeg','-v','error','-y']
    for p in [Path('experiments/out/salvage_run_pilot/final_repair_smooth/review/front.mp4'),review/'front.mp4',review/'side_high.mp4',review/'opposite.mp4']:
        cmd+=['-i',str(p)]
    filters=';'.join(f'[{i}:v]scale=512:288,fps=30,setsar=1,pad=512:324:0:36[v{i}]' for i in range(4))
    filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    cmd+=['-i',str(review/'labels.png'),'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-crf','18',str(review/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'comparison.mp4'),'-vf',r'select=not(mod(n\,3)),scale=512:324,tile=2x4','-frames:v','1',str(review/'contact_sheet.png')],check=True)
    rig=load_rig(OUT/'rig_data.npz');p=np.load(OUT/'pose_checks.npz');dest=OUT/'poses';dest.mkdir(exist_ok=True)
    bvh.write(build_bvh(rig,p['R'],p['t'],24),dest/'checks.bvh')
    export_skeletal(Settings(),OUT/'rigged.glb',dest/'checks.bvh',dest,preview=False,bake_npz=dest/'bake.npz',log_dir=dest)
    for view in ['front','side_high']:
        render(dest/'animated.glb',dest/'bake.npz',view,dest/f'{view}.mp4',['--sample-frames','1','2','3'])
    sheet=Image.new('RGB',(1536,648),'#19202a');draw=ImageDraw.Draw(sheet)
    for i,name in enumerate(['Standing','Crouch','Raised knee']):
        for j,view in enumerate(['front','side_high']):
            sheet.paste(Image.open(dest/f'{view}_{i+1:03}.png'),(i*512,j*324+36))
            draw.text((i*512+12,j*324+8),f'{name} / {view}',font=font,fill='white')
    sheet.save(review/'named_poses.png')
    print(review/'comparison.mp4',flush=True)


if __name__=='__main__':main()
