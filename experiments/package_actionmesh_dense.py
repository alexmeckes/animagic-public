from pathlib import Path
import subprocess,json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_actionmesh_dense';RAW=ROOT/'experiments/out/raccoon_actionmesh_materials';OLD=ROOT/'experiments/out/raccoon_actionmesh_landmarks'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',24);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18);folder=OUT/'comparison-frames';folder.mkdir(exist_ok=False)
for i in range(31):
 im=Image.new('RGB',(1440,1000),(237,241,246));d=ImageDraw.Draw(im)
 for x,label in [(12,'ACTIONMESH / RECOVERED'),(492,'HYBRID / ORIGINAL MESH'),(972,'PRIOR / SKELETAL TRANSFER')]:d.text((x,12),label,font=font,fill=(25,40,55))
 for row,(view,rawview) in enumerate([('side','x'),('opposite','minus_x')]):
  for col,p in enumerate([RAW/f'render-{rawview}'/f'{i:04d}.png',OUT/f'candidate-{view}'/f'{i:04d}.png',OLD/f'target-{view}'/f'{i:04d}.png']):im.paste(Image.open(p).resize((480,400)),(col*480,60+row*470))
  d.text((12,470+row*470),f'{i/8:.3f}s | '+('Source-facing view' if row==0 else 'Opposite view')+' | Native 8 fps',font=small,fill=(25,40,55))
 d.text((492,470),'Dense motion + shape preservation',font=small,fill=(25,40,55));d.text((972,470),'36 landmarks + bone rotations',font=small,fill=(25,40,55));im.save(folder/f'{i:04d}.png')
for fps,name in [(8,'comparison.mp4'),(4,'comparison-half-speed.mp4')]:subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/name)],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'comparison.mp4'),'-filter_complex','fps=8,scale=1080:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'comparison.gif')],check=True)
Image.open(folder/'0012.png').save(OUT/'comparison.jpg',quality=94)
for chunk in range(3):
 inds=range(chunk*11,min(31,(chunk+1)*11));sheet=Image.new('RGB',(1440,230*((len(inds)+2)//3)),(237,241,246))
 for j,i in enumerate(inds):
  pair=Image.new('RGB',(720,330),(237,241,246));pair.paste(Image.open(OUT/'candidate-side'/f'{i:04d}.png').resize((360,300)),(0,30));pair.paste(Image.open(OUT/'candidate-opposite'/f'{i:04d}.png').resize((360,300)),(360,30));ImageDraw.Draw(pair).text((10,0),f'Frame{i} / {i/8:.3f}s',font=small,fill='black');sheet.paste(pair.resize((480,220)),(j%3*480,j//3*230))
 sheet.save(OUT/f'review-frames-{chunk}.jpg',quality=93)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=31,fps=8,half_speed_fps=4,panels=['textured generated ActionMesh','original mesh dense hybrid','previous original mesh skeleton transfer'],limits='GIF repeats for inspection only; no temporal smoothing; different output shapes framed separately.'),indent=2)+'\n')
