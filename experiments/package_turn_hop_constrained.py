"""Source / raw / posthoc / decoder-boundary constraint evidence at native cadence."""
from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_turn_hop_constrained'
metrics=json.loads((OUT/'measurements.json').read_text())['methods'];n=len(metrics['constrained']['rows'])
def font(n,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)
def place(im,p,box):
 p=p.convert('RGBA');p.thumbnail(box[2:],Image.Resampling.LANCZOS);im.paste(p,(box[0]+(box[2]-p.width)//2,box[1]+(box[3]-p.height)//2),p)
for view in ['x','minus_x','quarter']:
 folder=OUT/f'comparison-{view}-frames';folder.mkdir(exist_ok=False)
 for i in range(31):
  im=Image.new('RGB',(1920,760),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,1920,94),fill='#14283b')
  d.text((24,15),'Can earlier shape constraints prevent the tearing?',font=font(34,True),fill='white')
  d.text((24,60),'Same video and saved motion predictions. Only when shape constraints are applied changes.',font=font(24),fill='#c0d3e6')
  columns=[('AI VIDEO','Original generated action',None),('RAW RECOVERY','Unchanged baseline','baseline'),('REPAIR AFTERWARD','Previous shape-repair test','posthoc'),('CONSTRAIN DURING DECODE','Before reusing predicted meshes','constrained')]
  for k,(title,sub,name) in enumerate(columns):
   x=480*k+8;d.rounded_rectangle((x,108,x+464,644),radius=12,fill='#f8fafc');d.text((x+12,125),title,font=font(23,True),fill='#142d46');d.text((x+12,162),sub,font=font(21),fill='#476078')
   p=OUT/f'input/{i:04d}.png' if name is None else OUT/name/f'render-{view}/{i:04d}.png'
   if p.exists():place(im,Image.open(p),(x+4,202,456,380))
   else:d.text((x+20,355),'STOPPED: ANCHOR REJECTED',font=font(23,True),fill='#923d3d')
   if name and i<len(metrics[name]['rows']):
    r=metrics[name]['rows'][i]['regions']['whole'];d.text((x+12,609),f'Edges stretched >2x: {100*r["fraction_edges_over2"]:.1f}%',font=font(22),fill='#476078')
   elif name is None:d.text((x+12,609),f'{i/6:.2f} s | source sample',font=font(22),fill='#476078')
  d.text((24,669),'Blue columns show actual dense surfaces. No original-mesh transfer, skeleton or skin.',font=font(26),fill='#142d46')
  d.text((24,715),'A lower stretch score does not prove correct shape or motion. Playback uses31 native poses at6fps.',font=font(24),fill='#6b4e2d')
  im.save(folder/f'{i:04d}.png')
 for start in [0,8,16,24]:
  sheet=Image.new('RGB',(1920,260*min(8,31-start)),'#e7edf4');d=ImageDraw.Draw(sheet)
  for row,i in enumerate(range(start,min(start+8,31))):
   d.text((10,row*260+4),f'f{i:02d} / {i/6:.2f}s | source / raw / posthoc / decoder constraints ({view})',font=font(20),fill='#142d46')
   for k,name in enumerate([None,'baseline','posthoc','constrained']):
    p=OUT/f'input/{i:04d}.png' if name is None else OUT/name/f'render-{view}/{i:04d}.png'
    if p.exists():place(sheet,Image.open(p),(k*480+5,row*260+30,470,225))
  sheet.save(OUT/f'review-{view}-{start:02d}.jpg',quality=95)
  sheet.thumbnail((1344,1500));sheet.save(OUT/f'compact-{view}-{start:02d}.jpg',quality=95)
 subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-frames:v','31','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/f'comparison-{view}.mp4')],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/f'comparison-{view}.mp4'),'-filter_complex','fps=6,scale=1440:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/f'comparison-{view}.gif')],check=True)
 subprocess.run(['ffmpeg','-v','error','-i',str(OUT/f'comparison-{view}.mp4'),'-f','null','-'],check=True)
Image.open(OUT/'comparison-x-frames/0030.png').save(OUT/'comparison-still.png')
print('All3 comparison videos and GIFs packaged and movies fully decoded.')
