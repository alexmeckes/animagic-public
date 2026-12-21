"""Fixed-camera before/after review of the actual exported arm correction."""
import json
import subprocess
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont
from animagic.config import Settings
from animagic.rig import load_rig
from experiments.refit_salvage_arms import OUT, PILOT, CHAR


def main(out=OUT, before=None, before_label='Before: arms wide / front',
         after_label='After: constrained arms / front'):
    before = PILOT/'review/front.mp4' if before is None else Path(before)
    result=json.loads((out/'result.json').read_text())
    q=json.loads(Path(result['quality']).read_text())['artifacts']['glb']
    rig=load_rig(CHAR/'rig/rig_data.npz')
    review=out/'review';review.mkdir(exist_ok=True)
    for view in ['front','side_high','opposite']:
        cmd=[str(Settings().blender_bin),'-b','--factory-startup','--python','experiments/blender_review_export.py',
            '--','--input',q['path'],'--cache',q['bake'],'--cameras',str(PILOT/'review/cameras.json'),
            '--view',view,'--fixed-camera',str(PILOT/f'review/{view}.camera.json'),
            '--out',str(review/f'{view}.mp4'),f'--floor={rig.verts_world[:,2].min()}']
        with (review/f'{view}.log').open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('Rendered',view,flush=True)
    labels=Image.new('RGBA',(1024,648),(0,0,0,0));d=ImageDraw.Draw(labels)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    for i,label in enumerate([before_label,after_label,
                               'After: source side','After: opposite side']):
        x,y=i%2*512,i//2*324;d.rectangle((x,y,x+511,y+35),fill='#19202a');d.text((x+12,y+7),label,fill='white',font=font)
    labels.save(review/'labels.png')
    cmd=['ffmpeg','-v','error','-y']
    for path in [before,review/'front.mp4',review/'side_high.mp4',review/'opposite.mp4']:
        cmd+=['-i',str(path)]
    filters=';'.join(f'[{i}:v]scale=512:288,fps=24,setsar=1,pad=512:324:0:36[v{i}]' for i in range(4))
    filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    cmd+=['-i',str(review/'labels.png'),'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-crf','18',str(review/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'comparison.mp4'),'-vf','fps=1,scale=512:324,tile=2x4',
                    '-frames:v','1',str(review/'contact_sheet.png')],check=True)
    print(review/'comparison.mp4',flush=True)


if __name__=='__main__':main()
