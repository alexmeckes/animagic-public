"""Compare the Salvage stride candidate with the previous retained run."""
import argparse
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont
from experiments.render_salvage_authored import render


def main(out, baseline=Path('experiments/out/salvage_run_pilot/final_repair_smooth/review/front.mp4'),
         before_label='Salvage / previous repaired run', candidate_label='Salvage / whole-stride solve',
         side_label='New solve'):
    review=out/'review';review.mkdir(exist_ok=True)
    for view in ['front','side_high','opposite']:
        render(out/'animated.glb',out/'quality/glb_reimport.npz',view,review/f'{view}_cycle.mp4',
               ['--first-frame','0','--drop-closure'])
        subprocess.run(['ffmpeg','-v','error','-y','-stream_loop','5','-i',str(review/f'{view}_cycle.mp4'),
                        '-c','copy',str(review/f'{view}.mp4')],check=True)
        print(view,'rendered',flush=True)
    im=Image.new('RGBA',(1024,648),(0,0,0,0));d=ImageDraw.Draw(im)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    labels=[before_label,candidate_label,
            side_label+' / source side',side_label+' / opposite side']
    for i,label in enumerate(labels):
        x,y=i%2*512,i//2*324;d.rectangle((x,y,x+511,y+35),fill='#19202a')
        d.text((x+10,y+8),label,font=font,fill='white')
    im.save(review/'labels.png');cmd=['ffmpeg','-v','error','-y']
    for path in [baseline,
                 review/'front.mp4',review/'side_high.mp4',review/'opposite.mp4']:
        cmd+=['-i',str(path)]
    filters=';'.join(f'[{i}:v]scale=512:288,fps=30,setsar=1,pad=512:324:0:36[v{i}]' for i in range(4))
    filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    cmd+=['-i',str(review/'labels.png'),'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-crf','18',str(review/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'comparison.mp4'),'-vf',
        r'select=not(mod(n\,4)),scale=512:324,tile=2x4','-frames:v','1',str(review/'contact_sheet.png')],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
