"""Full source/raw/shape-repair comparisons, including opposing views."""
from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_turn_hop_shape'
def font(n,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)
def place(im,p,box):
 p=p.convert('RGBA');p.thumbnail(box[2:],Image.Resampling.LANCZOS);im.paste(p,(box[0]+(box[2]-p.width)//2,box[1]+(box[3]-p.height)//2),p)
metrics=json.loads((OUT/'measurements.json').read_text())
for view in ['x','minus_x','quarter']:
 frames=OUT/f'comparison-{view}-frames';frames.mkdir(exist_ok=False)
 for i in range(31):
  im=Image.new('RGB',(1500,760),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,1500,91),fill='#14283b')
  d.text((25,14),'Turning hop: repair the mesh, then judge the motion',font=font(32,True),fill='white')
  d.text((25,57),'Same source and recovery. Earlier shape-preserving solver, unchanged settings. No heading correction.',font=font(21),fill='#c0d3e6')
  for k,(title,sub,p) in enumerate([('AI VIDEO','Same-time source frame',OUT/f'input/{i:04d}.png'),('RAW RECOVERY','Before local shape repair',OUT/f'baseline/render-{view}/{i:04d}.png'),('SHAPE-REPAIR TEST','After local shape repair',OUT/f'shape/render-{view}/{i:04d}.png')]):
   x=k*500+10;d.rounded_rectangle((x,106,x+480,645),radius=12,fill='#f8fafc');d.text((x+16,124),title,font=font(25,True),fill='#142d46');d.text((x+16,160),sub,font=font(21),fill='#476078');place(im,Image.open(p),(x+8,201,464,387))
   if k:
    name='baseline' if k==1 else 'shape';r=metrics['regions'][name]['whole']['rows'][i]
    d.text((x+16,612),f'Edges stretched >2x: {100*r["fraction_edges_over2"]:.1f}%',font=font(21),fill='#476078')
   else:d.text((x+16,612),f'{i/6:.2f} s — sampled at 6 fps',font=font(21),fill='#476078')
  d.text((25,669),'Blue surfaces are the actual recovery and repair — no original-mesh transfer, skeleton or skin.',font=font(23),fill='#142d46')
  d.text((25,712),'Shape and motion must both pass. Better strain measurements alone do not qualify the animation.',font=font(22),fill='#6b4e2d')
  im.save(frames/f'{i:04d}.png')
 for start in [0,8,16,24]:
  sheet=Image.new('RGB',(1500,260*min(8,31-start)),'#e7edf4');d=ImageDraw.Draw(sheet)
  for row,i in enumerate(range(start,min(start+8,31))):
   d.text((10,row*260+4),f'f{i:02d} / {i/6:.2f}s | AI source / raw surface / repaired surface ({view})',font=font(18),fill='#142d46')
   for k,p in enumerate([OUT/f'input/{i:04d}.png',OUT/f'baseline/render-{view}/{i:04d}.png',OUT/f'shape/render-{view}/{i:04d}.png']):place(sheet,Image.open(p),(k*500+5,row*260+30,490,225))
  sheet.save(OUT/f'review-{view}-{start:02d}.jpg',quality=94)
 subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(frames/'%04d.png'),'-frames:v','31','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/f'comparison-{view}.mp4')],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/f'comparison-{view}.mp4'),'-filter_complex','fps=6,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/f'comparison-{view}.gif')],check=True)
 subprocess.run(['ffmpeg','-v','error','-i',str(OUT/f'comparison-{view}.mp4'),'-f','null','-'],check=True)
Image.open(OUT/'comparison-x-frames/0030.png').save(OUT/'comparison-still.png')
print('Packaged all31 poses from three views, source/raw/repaired surfaces.')
