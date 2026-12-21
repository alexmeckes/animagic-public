"""Compose the native-reference comparison renders into labeled videos and contact sheets."""
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def main():
    root=Path('experiments/out/refinement_review')
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23)
    small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',14)
    labels=Image.new('RGBA',(1920,720),(0,0,0,0))
    draw=ImageDraw.Draw(labels)
    for row,view in enumerate(['Fitted side view','Unseen front view']):
        for col,label in enumerate(['Native ground truth','Previous refinement','Corrected hinge constraint']):
            x,y=col*640,row*360
            draw.rectangle((x,y,x+639,y+43),fill=(25,30,38,255))
            draw.text((x+12,y+2),label,font=font,fill='white')
            draw.text((x+12,y+27),view,font=small,fill='white')
    labels.save(root/'labels.png')
    for action in ['walk','run']:
        paths=[root/action/variant/view/'preview.mp4' for view in ['side_high','front']
               for variant in ['truth','previous','corrected']]
        cmd=['ffmpeg','-v','error','-y']
        for p in paths:
            cmd+=['-i',str(p)]
        cmd+=['-i',str(root/'labels.png'),'-filter_complex',
              '[0:v][1:v][2:v][3:v][4:v][5:v]xstack=inputs=6:layout=0_0|640_0|1280_0|0_360|640_360|1280_360[grid];[grid][6:v]overlay=0:0[out]',
              '-map','[out]','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(root/f'{action}_comparison.mp4')]
        subprocess.run(cmd,check=True)
        canvas=Image.new('RGB',(1920,720),'white')
        for col,t in enumerate([.25,.75,1.25,1.75]):
            p=root/f'{action}_frame_{col}.png'
            subprocess.run(['ffmpeg','-v','error','-y','-ss',str(t),'-i',str(root/f'{action}_comparison.mp4'),
                            '-frames:v','1','-vf','scale=960:360',str(p)],check=True)
            canvas.paste(Image.open(p),(col%2*960,col//2*360))
        canvas.save(root/f'{action}_contact_sheet.jpg')
        print(root/f'{action}_comparison.mp4',flush=True)


if __name__=='__main__':
    main()
