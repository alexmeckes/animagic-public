from pathlib import Path
import subprocess,json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_actionmesh_materials';RAW=ROOT/'experiments/out/raccoon_actionmesh';RIG=ROOT/'experiments/out/raccoon_actionmesh_landmarks'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',24);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18);folder=OUT/'comparison-frames';folder.mkdir(exist_ok=False)
for i in range(31):
 im=Image.new('RGB',(1440,1000),(237,241,246));d=ImageDraw.Draw(im)
 for x,label in [(12,'ACTIONMESH / BLUE'),(492,'ACTIONMESH / TEXTURED'),(972,'ORIGINAL RIG / PRIOR TEST')]:d.text((x,12),label,font=font,fill=(25,40,55))
 for row,(view,rigview) in enumerate([('x','side'),('minus_x','opposite')]):
  panels=[RAW/f'render-{view}'/f'{i:04d}.png',OUT/f'render-{view}'/f'{i:04d}.png',RIG/f'target-{rigview}'/f'{i:04d}.png']
  for col,p in enumerate(panels):im.paste(Image.open(p).resize((480,400)),(col*480,60+row*470))
  d.text((12,470+row*470),f'{i/8:.3f}s | '+('Source-facing view' if row==0 else 'Opposite view')+' | Native 8 fps',font=small,fill=(25,40,55))
 d.text((492,470),'Same recovered geometry + animation',font=small,fill=(25,40,55));d.text((972,470),'Different mesh; skeletal transfer',font=small,fill=(25,40,55));im.save(folder/f'{i:04d}.png')
for fps,name in [(8,'comparison.mp4'),(4,'comparison-half-speed.mp4')]:subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/name)],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'comparison.mp4'),'-filter_complex','fps=8,scale=1080:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'comparison.gif')],check=True)
Image.open(folder/'0012.png').save(OUT/'comparison.jpg',quality=94)
for chunk in range(3):
 inds=range(chunk*11,min(31,(chunk+1)*11));sheet=Image.new('RGB',(1440,300*((len(inds)+2)//3)),(237,241,246))
 for j,i in enumerate(inds):
  panel=Image.open(OUT/'render-x'/f'{i:04d}.png').resize((360,300));other=Image.open(OUT/'render-minus_x'/f'{i:04d}.png').resize((360,300));pair=Image.new('RGB',(720,320),(237,241,246));pair.paste(panel,(0,20));pair.paste(other,(360,20));ImageDraw.Draw(pair).text((10,0),f'Frame{i} / {i/8:.3f}s',font=small,fill='black');pair=pair.resize((480,214));sheet.paste(pair,(j%3*480,j//3*300))
 sheet.save(OUT/f'review-frames-{chunk}.jpg',quality=93)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=31,fps=8,half_speed_fps=4,panels=['raw ActionMesh','same ActionMesh with transferred material','previous original-rig transfer'],limits='GIF repeats for inspection; not a seamless loop.'),indent=2)+'\n')
