"""Prepare complete source coverage and honest normal-speed review media."""
from pathlib import Path
import subprocess,json
from PIL import Image,ImageDraw,ImageFont,ImageOps
P=Path(__file__).resolve().parents[1]/'experiments/out/boar_walk';F=P/'frames';F.mkdir(exist_ok=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(P/'source.mp4'),'-vf','fps=6','-start_number','0',str(F/'%04d.png')],check=True)
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
files=sorted(F.glob('*.png'))
for offset in range(0,len(files),12):
 sheet=Image.new('RGB',(1200,900),(22,27,37));draw=ImageDraw.Draw(sheet)
 for j,f in enumerate(files[offset:offset+12]):
  x=(j%4)*300;y=(j//4)*300;sheet.paste(ImageOps.contain(Image.open(f).convert('RGB'),(300,276)),(x,y+24));draw.text((x+8,y+3),f'{(offset+j)/6:.2f}s',fill='white',font=font)
 sheet.save(P/f'contact-sheet-{offset:02d}.jpg')
subprocess.run(['ffmpeg','-y','-v','error','-i',str(P/'source.mp4'),'-filter_complex','fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(P/'source-preview.gif')],check=True)
meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(P/'source.mp4')]))
(P/'media-probe.json').write_text(json.dumps(meta,indent=2))
# Native-frame coverage is separate from the 6fps motion input.
import cv2
cap=cv2.VideoCapture(str(P/'source.mp4'));fps=cap.get(cv2.CAP_PROP_FPS);native=[]
while True:
 ok,bgr=cap.read()
 if not ok:break
 native.append(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
cap.release()
for offset in range(0,len(native),20):
 sheet=Image.new('RGB',(1500,1040),(22,27,37));draw=ImageDraw.Draw(sheet)
 for j,im in enumerate(native[offset:offset+20]):
  x=j%5*300;y=j//5*260;sheet.paste(ImageOps.contain(im,(300,234)),(x,y+25));draw.text((x+5,y+3),f'{offset+j:03d} / {(offset+j)/fps:.3f}s',fill='white',font=font)
 sheet.save(P/f'native-sheet-{offset:03d}.jpg',quality=94)
print('Source frames and preview prepared; native frames',len(native))
