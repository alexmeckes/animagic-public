"""Source, raw surface, and original rig at matched native timestamps."""
from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_actionmesh_landmarks';RAW=ROOT/'experiments/out/raccoon_actionmesh'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
inputs=[Image.open(p).convert('RGBA') for p in sorted((RAW/'input').glob('*.png'))];b=[im.getchannel('A').getbbox() for im in inputs];box=(min(a[0] for a in b)-30,min(a[1] for a in b)-30,max(a[2] for a in b)+30,max(a[3] for a in b)+30)
folder=OUT/'comparison-frames';folder.mkdir(exist_ok=True);parents=[a['parent'] for a in json.loads((OUT/'target-anatomy.json').read_text())];projections=json.loads((OUT/'landmark-projections.json').read_text())
for i in range(31):
 im=Image.new('RGB',(1440,1030),(237,241,246));d=ImageDraw.Draw(im)
 for x,title in [(12,'SOURCE VIDEO'),(492,'ACTIONMESH SURFACE'),(972,'ORIGINAL RACCOON RIG')]:d.text((x,12),title,font=font,fill=(25,40,55))
 raw=inputs[i].crop(box);bg=Image.new('RGBA',raw.size,(205,215,228,255));raw=Image.alpha_composite(bg,raw).convert('RGB')
 for row,view in enumerate(['side','opposite']):
  panel0=raw.copy()
  if row:
   panel0=Image.open(OUT/f'source-{view}'/f'{i:04d}.png').convert('RGB');draw=ImageDraw.Draw(panel0);points=projections[view][i]
   for j,p in enumerate(points):
    if parents[j]>=0:draw.line((*points[parents[j]],*p),fill=(250,170,20),width=3)
    draw.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill=(255,240,60))
  panels=[panel0,Image.open(OUT/f'source-{view}'/f'{i:04d}.png'),Image.open(OUT/f'target-{view}'/f'{i:04d}.png')]
  for col,panel in enumerate(panels):
   panel=ImageOps.contain(panel,(480,400));im.paste(panel,(col*480+(480-panel.width)//2,60+row*465+(400-panel.height)//2))
  d.text((12,465+row*465),f'{i/8:.3f}s | '+('Source-facing view | Native 8 fps | No smoothing' if row==0 else 'Opposite view | Yellow: tracked landmarks, inferred joint centers'),font=small,fill=(25,40,55))
 d.text((492,985),'New recovered geometry',font=small,fill=(25,40,55));d.text((972,985),'Original mesh, bones, skin + material',font=small,fill=(25,40,55));im.save(folder/f'{i:04d}.png')
for fps,name in [(8,'comparison.mp4'),(4,'comparison-half-speed.mp4')]:
 subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/name)],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'comparison.mp4'),'-filter_complex','fps=8,scale=1080:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'comparison.gif')],check=True)
for chunk in range(3):
 inds=range(chunk*11,min(31,(chunk+1)*11));sheet=Image.new('RGB',(1440,300*((len(inds)+2)//3)),(237,241,246))
 for j,i in enumerate(inds):
  panel=Image.open(OUT/'target-side'/f'{i:04d}.png').resize((480,280));xy=(j%3*480,j//3*300);sheet.paste(panel,(xy[0],xy[1]+20));ImageDraw.Draw(sheet).text(xy,f'Frame {i} / {i/8:.3f}s',font=small,fill='black')
 sheet.save(OUT/f'all-target-frames-{chunk}.jpg',quality=92)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=31,fps=8,half_speed_fps=4,panels=['source / tracked source landmarks','raw ActionMesh','original rig'],limits='GIF repeats for inspection only. No loop closure or production contact acceptance.'),indent=2)+'\n')
