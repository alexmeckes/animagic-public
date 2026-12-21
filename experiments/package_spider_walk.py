"""Package actual GLB playback alongside its AI source, with true bone overlays."""
from pathlib import Path
import os
import json,subprocess
from PIL import Image,ImageDraw,ImageFont,ImageOps
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(Path(__file__).resolve().parents[1]/'experiments/out/spider_walk')));D=P/'delivery'
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',23);small=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',17)
source=D/'source-native';source.mkdir(exist_ok=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(P/'source.mp4'),'-start_number','0',str(source/'%04d.png')],check=True)
proj=json.loads((D/'skeleton-projections.json').read_text());out=D/'comparison';out.mkdir(exist_ok=True)
for i in range(121):
 a=Image.open(source/f'{i:04d}.png').convert('RGB');b=Image.open(D/f'render-front/{i:04d}.png').convert('RGB');draw=ImageDraw.Draw(b)
 for link in proj['front'][i]:
  xy=[tuple(v) for v in link];draw.line(xy,fill=(20,30,40),width=4);draw.line(xy,fill=(75,240,245),width=2)
  for x,y in xy:draw.ellipse((x-2,y-2,x+2,y+2),fill=(225,255,255))
 canvas=Image.new('RGB',(1200,600),(21,26,36));d=ImageDraw.Draw(canvas)
 d.text((20,15),'AI VIDEO  /  generated walking reference',font=font,fill='white');d.text((620,15),'RIGGED GLB  /  skeleton x-ray overlay',font=font,fill='white')
 canvas.paste(ImageOps.pad(a,(596,500)),(0,55));canvas.paste(b.resize((600,500)),(600,55))
 d.text((20,568),os.environ.get('ANIMAGIC_SPIDER_CAPTION','Five-second prototype • 8 legs • 43 SkinTokens bones • contact and seamless loop unqualified'),font=small,fill=(205,214,226))
 canvas.save(out/f'{i:04d}.png')
for name,folder in [('spider-walk-comparison',out),('spider-walk-preview',D/'render-front')]:
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'{name}.mp4')],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(P/'spider-walk-comparison.mp4'),'-filter_complex','fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(P/'spider-walk-comparison.gif')],check=True)
for offset in (0,8,16,24):
 sheet=Image.new('RGB',(1280,4*280),(22,27,37));draw=ImageDraw.Draw(sheet)
 for j,native in enumerate(range(offset,min(offset+8,31))):
  for v,view in enumerate(('front','back')):
   img=Image.open(D/f'render-{view}/{native*4:04d}.png').resize((320,267));x=(j%2)*640+v*320;y=(j//2)*280;sheet.paste(img,(x,y));draw.text((x+6,y+5),f'{native/6:.2f}s {view}',fill='black')
 sheet.save(D/f'review-{offset:02d}.jpg')
print('Actual skeletal comparison and review sheets saved')
