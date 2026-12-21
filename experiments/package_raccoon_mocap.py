"""Source and two raw nonhuman outputs, with both camera views."""
from pathlib import Path
import json,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_mocap_walk'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
folder=OUT/'comparison-frames';folder.mkdir(exist_ok=False)
for i in range(192):
    im=Image.new('RGB',(1600,1080),(237,241,246));d=ImageDraw.Draw(im)
    d.text((14,10),f'Nonhuman MoCapAnything test / saved raccoon / {i/24:.2f}s',font=font,fill=(20,30,45))
    for x,label in [(0,'AI source / tracking colors'),(400,'Recovered joints / geometric decoder'),(1000,'Direct learned rotations')]:d.text((x+12,52),label,font=font,fill=(20,30,45))
    source=Image.open(OUT/'inputs/crops'/f'{i:04d}.png').resize((400,400));im.paste(source,(0,115))
    im.paste(Image.open(OUT/'mesh-side_high'/f'{i:04d}.png'),(400,80))
    im.paste(Image.open(OUT/'inputs/reference_crop.png').resize((400,400)),(0,635))
    d.text((12,590),'Paired nonhuman rest reference',font=small,fill=(20,30,45))
    d.text((412,570),'Second view / original raccoon skin and materials',font=small,fill=(20,30,45))
    im.paste(Image.open(OUT/'mesh-three_quarter'/f'{i:04d}.png'),(400,600))
    d.text((12,1048),'Raw diagnostic motion. Root travel and floor contact are not recovered. No human motion, smoothing or skin repair.',font=small,fill=(20,30,45))
    im.save(folder/f'{i:04d}.png')
subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','19','-pix_fmt','yuv420p',str(OUT/'comparison.mp4')],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'comparison.mp4'),'-filter_complex','fps=16,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle','-loop','0',str(OUT/'comparison.gif')],check=True)
Image.open(folder/'0096.png').save(OUT/'comparison.jpg',quality=94)
sheet=Image.new('RGB',(1600,1080*4))
for k,i in enumerate([0,48,144,191]):sheet.paste(Image.open(folder/f'{i:04d}.png'),(0,k*1080))
sheet.save(OUT/'contact-sheet.jpg',quality=92)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=192,fps=24,seconds=8,views=['source-side high','three quarter'],loop='GIF repeats complete one-shot; seam not accepted as game cycle',source='Saved source, not a new video generation'),indent=2)+'\n')
