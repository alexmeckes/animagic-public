"""New-case comparison: generated source, recovered surface, original-mesh hybrid."""
from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh';DENSE=OUT/'dense';folder=OUT/'comparison-frames';folder.mkdir(exist_ok=True);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
for i in range(31):
 im=Image.new('RGB',(1440,990),(237,241,246));draw=ImageDraw.Draw(im)
 for x,label in [(10,'NEW AI VIDEO'),(490,'RAW ACTIONMESH'),(970,'ORIGINAL DOG / DENSE TRANSFER')]:draw.text((x,12),label,font=font,fill=(25,40,55))
 source=Image.open(OUT/'input'/f'{i:04d}.png').convert('RGBA');bg=Image.new('RGBA',source.size,(205,215,228,255));source=Image.alpha_composite(bg,source).convert('RGB')
 for row,(view,rawview) in enumerate([('side','x'),('opposite','minus_x')]):
  panels=[source,Image.open(OUT/f'render-{rawview}'/f'{i:04d}.png'),Image.open(DENSE/f'candidate-{view}'/f'{i:04d}.png')]
  for col,panel in enumerate(panels):
   panel=ImageOps.contain(panel,(480,400));im.paste(panel,(col*480+(480-panel.width)//2,60+row*450+(400-panel.height)//2))
  draw.text((10,470+row*450),f'{i/8:.3f}s | '+('Source view' if row==0 else 'Same single source; no second observation'),font=small,fill=(25,40,55));draw.text((490,470+row*450),'+X review' if row==0 else '-X review',font=small,fill=(25,40,55))
 draw.text((10,962),'31 native frames at 8 fps | No paw correction or smoothing | GIF repeats for inspection, not a qualified loop',font=small,fill=(70,70,70));im.save(folder/f'{i:04d}.png')
for fps,name in [(8,'comparison.mp4'),(4,'comparison-half-speed.mp4')]:subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/name)],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'comparison.mp4'),'-filter_complex','fps=8,scale=1080:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'comparison.gif')],check=True)
for tag,folder0 in [('raw',OUT),('dense',DENSE)]:
 for chunk in range(3):
  ids=list(range(chunk*11,min(31,(chunk+1)*11)));sheet=Image.new('RGB',(1440,260*((len(ids)+2)//3)),(237,241,246))
  for j,i in enumerate(ids):
   pair=Image.new('RGB',(960,510),(237,241,246));ImageDraw.Draw(pair).text((12,5),f'Frame {i} | {i/8:.3f}s | {tag}',font=small,fill='black')
   views=['render-x','render-minus_x'] if tag=='raw' else ['candidate-side','candidate-opposite']
   for col,view in enumerate(views):pair.paste(Image.open(folder0/view/f'{i:04d}.png').resize((480,400)),(col*480,45))
   sheet.paste(pair.resize((480,255)),(j%3*480,j//3*260))
  sheet.save(OUT/f'{tag}-review-{chunk}.jpg',quality=94)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=31,fps=8,panels=['AI source','Raw ActionMesh','Original dog dense transfer'],views=['+X','-X'],limits='Single source repeated in both rows; not synchronized multiview input. Outputs framed independently. No timing/paw cleanup or seamless loop.'),indent=2)+'\n')
