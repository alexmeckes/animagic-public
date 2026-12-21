"""Matched-camera baseline versus shape-only paw trial, both sides."""
from pathlib import Path
import subprocess,json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_actionmesh_paw_orientation';BASE=ROOT/'experiments/out/raccoon_actionmesh_dense'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',24);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
folder=OUT/'comparison-frames';folder.mkdir(exist_ok=False)
for i in range(31):
 im=Image.new('RGB',(1200,1100),(237,241,246));d=ImageDraw.Draw(im)
 for x,label in [(12,'BEFORE / DENSE HYBRID'),(612,'TEST / PAW + ANKLE FIT')]:d.text((x,12),label,font=font,fill=(25,40,55))
 for row,view in enumerate(['side','opposite']):
  for col,root in enumerate([BASE,OUT]):im.paste(Image.open(root/f'candidate-{view}'/f'{i:04d}.png').resize((600,500)),(col*600,50+row*520))
  d.text((12,530+row*520),f'Frame {i} | {i/8:.3f}s | '+('+X view' if row==0 else '-X view'),font=small,fill=(25,40,55))
 d.text((612,1072),'Same paw paths; remaining ankle strain',font=small,fill=(120,40,30));im.save(folder/f'{i:04d}.png')
for fps,name in [(8,'comparison.mp4'),(4,'comparison-half-speed.mp4')]:subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/name)],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'comparison.mp4'),'-filter_complex','fps=8,scale=960:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'comparison.gif')],check=True)
for chunk in range(3):
 inds=list(range(chunk*11,min(31,(chunk+1)*11)));sheet=Image.new('RGB',(1440,330*((len(inds)+2)//3)),(237,241,246))
 for j,i in enumerate(inds):
  pair=Image.new('RGB',(960,640),(237,241,246))
  for row,view in enumerate(['side','opposite']):
   for col,root in enumerate([BASE,OUT]):pair.paste(Image.open(root/f'candidate-{view}'/f'{i:04d}.png').resize((480,300)),(col*480,30+row*300))
  ImageDraw.Draw(pair).text((10,0),f'Frame {i}: before left / paw test right',font=small,fill='black');sheet.paste(pair.resize((480,320)),(j%3*480,j//3*330))
 sheet.save(OUT/f'review-frames-{chunk}.jpg',quality=94)
# Unscaled source crops retain readable paw/ankle detail.
for i in [12,18,28]:
 sheet=Image.new('RGB',(1200,740),(237,241,246));d=ImageDraw.Draw(sheet)
 for row,view in enumerate(['side','opposite']):
  for col,root in enumerate([BASE,OUT]):
   tile=Image.open(root/f'candidate-{view}'/f'{i:04d}.png').crop((110,280,610,560)).resize((600,336));sheet.paste(tile,(col*600,34+row*350))
 d.text((12,8),f'Frame {i} / before left, paw + ankle fit right / both views',font=small,fill='black');sheet.save(OUT/f'paw-closeup-{i}.jpg',quality=95)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=31,fps=8,half_speed_fps=4,panels=['Frozen dense hybrid','Phase-guided paw and ankle fit'],limits='Repeating inspection GIF; not a seamless loop. No temporal filtering or ground lock. Paw pitch prior applied in visually marked phases. Right ankle transition gates failed.'),indent=2)+'\n')
