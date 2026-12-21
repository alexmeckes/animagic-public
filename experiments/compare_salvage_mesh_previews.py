"""Compose fixed-camera before/after previews without altering the animations."""
import argparse
import json
from pathlib import Path
import subprocess
from PIL import Image,ImageDraw,ImageFont


def main(before,after):
    for view in ['front','side_high','opposite']:
        assert json.loads((before/f'{view}.camera.json').read_text()) == json.loads((after/f'{view}.camera.json').read_text())
    labels=Image.new('RGBA',(1024,648),(0,0,0,0));draw=ImageDraw.Draw(labels)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    for i,label in enumerate(['Before / front','Whole-body correction / front','Before / side','Whole-body correction / side']):
        x,y=i%2*512,i//2*324;draw.rectangle((x,y,x+511,y+35),fill='#19202a');draw.text((x+10,y+8),label,font=font,fill='white')
    labels.save(after/'comparison_labels.png')
    cmd=['ffmpeg','-v','error','-y']
    for p in [before/'front.mp4',after/'front.mp4',before/'side_high.mp4',after/'side_high.mp4']:cmd+=['-i',str(p)]
    filters=';'.join(f'[{i}:v]pad=512:324:0:36[v{i}]' for i in range(4))
    filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    subprocess.run(cmd+['-i',str(after/'comparison_labels.png'),'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(after/'comparison.mp4')],check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(after/'comparison.mp4'),'-vf','setpts=2*PTS','-r','24','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(after/'comparison_half_speed.mp4')],check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(after/'comparison.mp4'),'-vf',r'select=not(mod(n\,7)),scale=640:405,tile=2x3','-frames:v','1',str(after/'comparison_sheet.png')],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('before',type=Path);p.add_argument('after',type=Path)
    args=p.parse_args();main(args.before,args.after)
