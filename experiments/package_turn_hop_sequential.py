"""Readable source/raw/corrected preview plus four-column evidence sheets."""
from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_sequential';S=P/'spatial'
def font(n,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)
def place(im,p,box):
 p=p.convert('RGBA');p.thumbnail(box[2:],Image.Resampling.LANCZOS);im.paste(p,(box[0]+(box[2]-p.width)//2,box[1]+(box[3]-p.height)//2),p)
metrics=json.loads((P/'measurements.json').read_text())
for view in ['x','minus_x','quarter']:
 folder=P/f'comparison-{view}-frames';folder.mkdir(exist_ok=False)
 for i in range(31):
  im=Image.new('RGB',(1500,760),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,1500,95),fill='#14283b')
  d.text((24,15),'Tracking forward from the intact pose',font=font(34,True),fill='white')
  d.text((24,61),'Same saved shapes. Each step starts from the previous tracked mesh; no later torn poses used.',font=font(22),fill='#c0d3e6')
  paths=[P/f'input/{i:04d}.png',S/f'render-raw-{view}/{i:04d}.png',P/f'render-{view}/{i:04d}.png']
  labels=[('AI VIDEO','Same-time source frame'),('ORIGINAL TRACKING','Frozen ActionMesh recovery'),('SEQUENTIAL TRACKING','Previous pose + two-way surface fit')]
  for k,((title,sub),path) in enumerate(zip(labels,paths)):
   x=k*500+10;d.rounded_rectangle((x,110,x+480,645),radius=12,fill='#f8fafc');d.text((x+12,129),title,font=font(25,True),fill='#142d46');d.text((x+12,167),sub,font=font(22),fill='#476078');place(im,Image.open(path),(x+5,205,470,386))
   if k:
    name='raw' if k==1 else 'sequential';row=metrics['methods'][name]['regions']['whole']['rows'][i]
    foot=f'Edges stretched >2x: {row["fraction_edges_over2"]*100:.1f}%'
   else:foot=f'{i/6:.2f} s | native sample {i:02d}'
   d.text((x+12,611),foot,font=font(22),fill='#476078')
  status='Opening through frame 15 unchanged.' if i<16 else f'Matches used in final solve: {metrics["coverage"][str(i)]["whole"]["accepted_fraction"]*100:.0f}%. Unmatched points remain uncertain.'
  d.text((24,669),status,font=font(23),fill='#142d46')
  d.text((24,712),'Dense mesh diagnostic at 6 fps. No temporal smoothing, original-mesh transfer, skeleton or game export.',font=font(22),fill='#6b4e2d')
  im.save(folder/f'{i:04d}.png')
 for start in [0,8,16,24]:
  sheet=Image.new('RGB',(2250,265*min(8,31-start)),'#e7edf4');d=ImageDraw.Draw(sheet)
  for row,i in enumerate(range(start,min(start+8,31))):
   d.text((10,row*265+4),f'f{i:02d} / {i/6:.2f}s | source / raw / previous repair / independent target / sequential ({view})',font=font(20),fill='#142d46')
   paths=[P/f'input/{i:04d}.png',S/f'render-raw-{view}/{i:04d}.png',P/f'previous/render-{view}/{i:04d}.png',S/f'render-independent-{view}/{i:04d}.png',P/f'render-{view}/{i:04d}.png']
   for k,path in enumerate(paths):place(sheet,Image.open(path),(k*450+5,row*265+30,440,230))
  sheet.save(P/f'review-{view}-{start:02d}.jpg',quality=95);sheet.thumbnail((1500,1600));sheet.save(P/f'compact-{view}-{start:02d}.jpg',quality=95)
 subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-frames:v','31','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(P/f'comparison-{view}.mp4')],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(P/f'comparison-{view}.mp4'),'-filter_complex','fps=6,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(P/f'comparison-{view}.gif')],check=True)
 subprocess.run(['ffmpeg','-v','error','-i',str(P/f'comparison-{view}.mp4'),'-f','null','-'],check=True)
Image.open(P/'comparison-x-frames/0030.png').save(P/'comparison-still.png')
print('All comparison movies decoded successfully.')
