"""Labeled source/SAM/MoCap comparison, two views, full native-time clip."""
from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/human_mocap_walk'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
folder=OUT/'mesh-comparison-frames';folder.mkdir(exist_ok=True)
for i in range(145):
    im=Image.new('RGB',(1600,1040),(237,241,246));draw=ImageDraw.Draw(im)
    draw.text((16,10),f'Human-first MoCapAnything retest / same source walk / {i/24:.2f}s',font=font,fill=(20,30,45))
    for x,label in zip([0,400,800,1200],['AI source video','SAM baseline','MoCap joint motion','MoCap rotation-derived motion']):
        draw.text((x+14,54),label,font=font,fill=(20,30,45))
    source=Image.open(OUT/'crops'/f'{i:04d}.png').resize((400,400))
    im.paste(source,(0,100));im.paste(Image.open(OUT/'salvage/side'/f'{i:04d}.png'),(400,80))
    im.paste(Image.open(OUT/'reference_crop.png').resize((400,400)),(0,585))
    draw.text((14,548),'Rest reference only / no donor motion',font=small,fill=(30,40,55))
    im.paste(Image.open(OUT/'salvage/other'/f'{i:04d}.png'),(400,555))
    draw.text((414,535),'Second view of the same recovered motion',font=small,fill=(30,40,55))
    draw.text((14,1010),'Full unsmoothed walk on the original rig. Feet and head remain diagnostic. Shared floor placement is not contact recovery.',font=small,fill=(30,40,55))
    im.save(folder/f'{i:04d}.png')
subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','19','-pix_fmt','yuv420p',str(OUT/'mesh-comparison.mp4')],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'mesh-comparison.mp4'),'-filter_complex','fps=20,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle','-loop','0',str(OUT/'mesh-comparison.gif')],check=True)
Image.open(folder/'0096.png').save(OUT/'mesh-comparison.jpg',quality=95)
sheet=Image.new('RGB',(1600,1040*4))
for k,i in enumerate([0,72,96,120]):sheet.paste(Image.open(folder/f'{i:04d}.png'),(0,k*1040))
sheet.save(OUT/'mesh-contact-sheet.jpg',quality=92)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=145,fps=24,duration=145/24,layout=['source/reference','SAM raw transfer','MoCap joints via geometric transfer','MoCap FK positions via geometric transfer'],views=['side','other'],loop='GIF repeats the full diagnostic clip; seam not closed or accepted as a game loop',cleanup='None; compare native motion, not the earlier smoothed SAM game cycle'),indent=2)+'\n')
