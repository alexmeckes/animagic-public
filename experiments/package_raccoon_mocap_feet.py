"""Matched 48fps baseline/foot cleanup comparison, including half-speed playback."""
from pathlib import Path
import subprocess,json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_mocap_feet_bounded'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',26)
small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20)
folder=OUT/'comparison-frames';folder.mkdir(exist_ok=False)
for i in range(383):
    im=Image.new('RGB',(1200,1080),(237,241,246));d=ImageDraw.Draw(im)
    d.text((16,12),'BEFORE / recovered raccoon',font=font,fill=(25,40,55))
    d.text((616,12),'AFTER / smoother feet',font=font,fill=(25,40,55))
    d.text((16,48),f'Same stride and timing / normal speed / {i/48:.2f}s',font=small,fill=(40,55,70))
    im.paste(Image.open(OUT/'mesh-side_high'/f'{i:04d}.png'),(0,78))
    d.text((16,565),'Second angle / same original raccoon mesh and skin',font=small,fill=(40,55,70))
    im.paste(Image.open(OUT/'mesh-three_quarter'/f'{i:04d}.png'),(0,594))
    im.save(folder/f'{i:04d}.png')
header=Image.new('RGB',(1200,78),(237,241,246));d=ImageDraw.Draw(header)
d.text((16,12),'BEFORE / recovered raccoon',font=font,fill=(25,40,55))
d.text((616,12),'AFTER / smoother feet',font=font,fill=(25,40,55))
d.text((16,48),'HALF SPEED / same stride and timing / inspect paw motion',font=small,fill=(40,55,70));header.save(OUT/'half-speed-header.png')
for fps,name in [(48,'comparison.mp4'),(24,'comparison-half-speed.mp4')]:
    command=['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png')]
    if fps==24:command+=['-i',str(OUT/'half-speed-header.png'),'-filter_complex','[0:v][1:v]overlay=0:0']
    subprocess.run(command+['-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/name)],check=True)
Image.open(folder/'0192.png').save(OUT/'comparison.jpg',quality=94)
sheet=Image.new('RGB',(1200,1080*4))
for k,i in enumerate([0,96,288,382]):sheet.paste(Image.open(folder/f'{i:04d}.png'),(0,k*1080))
sheet.save(OUT/'contact-sheet.jpg',quality=92)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=383,fps=48,half_speed_fps=24,views=['side high','three quarter'],baseline='Frozen geometric decode with SLERP between native keys',candidate='Bounded local leg cleanup and cubic interpolation; no other bone edits',limits='One-shot; floor and contact unsolved.'),indent=2)+'\n')
