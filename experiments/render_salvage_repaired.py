"""Six repetitions of the actual loop export, with phase-matched input above."""
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from animagic.config import Settings
from animagic.rig import load_rig
from experiments.repair_salvage_cycle import OUT, SKIN, MOTION


def main(out_dir=OUT, skin_dir=SKIN):
    OUT, SKIN = Path(out_dir), Path(skin_dir)
    rig = load_rig(SKIN/'rig_data.npz')
    review = OUT/'review'; review.mkdir(exist_ok=True)
    cameras = Path('experiments/out/salvage_run_pilot/review')
    for view in ['front', 'side_high', 'opposite']:
        cmd = [str(Settings().blender_bin), '-b', '--factory-startup', '--python', 'experiments/blender_review_export.py',
            '--', '--input', str(OUT/'animated.glb'), '--cache', str(OUT/'quality/glb_reimport.npz'),
            '--cameras', str(cameras/'cameras.json'), '--view', view,
            '--fixed-camera', str(cameras/f'{view}.camera.json'), '--first-frame', '0', '--drop-closure',
            '--out', str(review/f'{view}_cycle.mp4'), f'--floor={rig.verts_world[:,2].min()}']
        with (review/f'{view}.log').open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        print('Rendered',view,flush=True)
        subprocess.run(['ffmpeg','-v','error','-y','-stream_loop','5','-i',str(review/f'{view}_cycle.mp4'),
                        '-c','copy',str(review/f'{view}.mp4')], check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(MOTION/'review/front.mp4'),
                    '-vf','trim=start_frame=114:end_frame=142,setpts=PTS-STARTPTS','-an',
                    '-c:v','libx264','-crf','18',str(review/'before_cycle.mp4')], check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-stream_loop','5','-i',str(review/'before_cycle.mp4'),
                    '-c','copy',str(review/'before.mp4')], check=True)
    labels = Image.new('RGBA',(1024,648),(0,0,0,0)); d=ImageDraw.Draw(labels)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    for i,label in enumerate(['Before: balanced input stride','After: skin + contacts + loop',
                               'Repaired loop: source side','Repaired loop: opposite side']):
        x,y=i%2*512,i//2*324; d.rectangle((x,y,x+511,y+35),fill='#19202a'); d.text((x+12,y+7),label,fill='white',font=font)
    labels.save(review/'labels.png')
    cmd=['ffmpeg','-v','error','-y']
    for name in ['before','front','side_high','opposite']:
        cmd+=['-i',str(review/f'{name}.mp4')]
    filters=';'.join(f'[{i}:v]scale=512:288,fps=24,setsar=1,pad=512:324:0:36[v{i}]' for i in range(4))
    filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    cmd+=['-i',str(review/'labels.png'),'-filter_complex',filters,'-map','[out]','-an',
          '-c:v','libx264','-crf','18',str(review/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    # Eight evenly spaced phases of one cycle; do not alias one image per stride.
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'comparison.mp4'),
                    '-vf',r'select=not(mod(n\,4)),scale=512:324,tile=2x4','-frames:v','1',
                    str(review/'contact_sheet.png')],check=True)
    print(review/'comparison.mp4',flush=True)


if __name__=='__main__':
    main()
