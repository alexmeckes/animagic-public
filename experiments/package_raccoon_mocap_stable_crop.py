"""Matched 24fps original/fixed-crop raw recovery comparison."""
from pathlib import Path
import subprocess,json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_mocap_stable_crop'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',26)
small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20)
folder=OUT/'comparison-frames';folder.mkdir(exist_ok=False)
for i in range(192):
    im=Image.new('RGB',(1200,1080),(237,241,246));d=ImageDraw.Draw(im)
    d.text((16,12),'BEFORE / per-frame crop',font=font,fill=(25,40,55))
    d.text((616,12),'AFTER / fixed video crop',font=font,fill=(25,40,55))
    d.text((16,48),f'Raw recovery / no smoothing / normal speed / {i/24:.2f}s',font=small,fill=(40,55,70))
    im.paste(Image.open(OUT/'mesh-side_high'/f'{i:04d}.png'),(0,78))
    d.text((16,565),'Second angle / same original raccoon mesh and skin',font=small,fill=(40,55,70))
    im.paste(Image.open(OUT/'mesh-three_quarter'/f'{i:04d}.png'),(0,594))
    im.save(folder/f'{i:04d}.png')
header=Image.new('RGB',(1200,78),(237,241,246));d=ImageDraw.Draw(header)
d.text((16,12),'BEFORE / per-frame crop',font=font,fill=(25,40,55))
d.text((616,12),'AFTER / fixed video crop',font=font,fill=(25,40,55))
d.text((16,48),'HALF SPEED / raw recovery / inspect paw motion',font=small,fill=(40,55,70));header.save(OUT/'half-speed-header.png')
for fps,name in [(24,'comparison.mp4'),(12,'comparison-half-speed.mp4')]:
    command=['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png')]
    if fps==12:command+=['-i',str(OUT/'half-speed-header.png'),'-filter_complex','[0:v][1:v]overlay=0:0']
    subprocess.run(command+['-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/name)],check=True)
Image.open(folder/'0096.png').save(OUT/'comparison.jpg',quality=94)
sheet=Image.new('RGB',(1200,1080*4))
for k,i in enumerate([0,48,144,191]):sheet.paste(Image.open(folder/f'{i:04d}.png'),(0,k*1080))
sheet.save(OUT/'contact-sheet.jpg',quality=92)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=192,fps=24,half_speed_fps=12,views=['side high','three quarter'],baseline='Original per-frame video crops, unfiltered geometric decode',candidate='Fixed full-clip union video crop; all other model tensors unchanged',limits='One-shot; floor and contact unsolved.'),indent=2)+'\n')
