"""Source / temporal deformation / independent spatial shape at each native sample."""
from pathlib import Path
import subprocess
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_latent_shapes'
def font(n,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)
def place(im,p,box):
 p=p.convert('RGBA');p.thumbnail(box[2:],Image.Resampling.LANCZOS);im.paste(p,(box[0]+(box[2]-p.width)//2,box[1]+(box[3]-p.height)//2),p)
for view in ['x','minus_x','quarter']:
 folder=P/f'comparison-{view}-frames';folder.mkdir(exist_ok=False)
 for i in range(31):
  im=Image.new('RGB',(1500,760),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,1500,95),fill='#14283b')
  d.text((24,15),'Where does the dog first go wrong?',font=font(34,True),fill='white')
  d.text((24,61),'Same saved motion predictions. Compare mesh-point tracking with independent shape decoding.',font=font(23),fill='#c0d3e6')
  paths=[P/f'input/{i:04d}.png',P/f'render-raw-{view}/{i:04d}.png',P/f'render-independent-{view}/{i:04d}.png']
  labels=[('AI VIDEO','Same-time source frame'),('MESH-POINT TRACKING','Existing ActionMesh recovery'),('INDEPENDENT 3D SHAPE','Spatial decoder only; no tracking')]
  for k,((title,sub),path) in enumerate(zip(labels,paths)):
   x=k*500+10;d.rounded_rectangle((x,110,x+480,645),radius=12,fill='#f8fafc');d.text((x+12,129),title,font=font(25,True),fill='#142d46');d.text((x+12,167),sub,font=font(22),fill='#476078');place(im,Image.open(path),(x+5,205,470,386))
   d.text((x+12,611),['Generated video','Same vertices through time','A separate mesh at each frame'][k],font=font(22),fill='#476078')
  d.text((24,669),f'{i/6:.2f} s | 31 native samples at 6 fps. No smoothing, pose correction or new motion generation.',font=font(23),fill='#142d46')
  d.text((24,712),'Independent shapes are a diagnostic: changing topology, no skeleton, not a game-ready animation.',font=font(23),fill='#6b4e2d')
  im.save(folder/f'{i:04d}.png')
 for start in [0,8,16,24]:
  sheet=Image.new('RGB',(1500,260*min(8,31-start)),'#e7edf4');d=ImageDraw.Draw(sheet)
  for row,i in enumerate(range(start,min(start+8,31))):
   d.text((10,row*260+4),f'f{i:02d} / {i/6:.2f}s | source / tracked mesh / independent shape ({view})',font=font(20),fill='#142d46')
   for k,path in enumerate([P/f'input/{i:04d}.png',P/f'render-raw-{view}/{i:04d}.png',P/f'render-independent-{view}/{i:04d}.png']):place(sheet,Image.open(path),(k*500+5,row*260+30,490,225))
  sheet.save(P/f'review-{view}-{start:02d}.jpg',quality=95);sheet.thumbnail((1050,1500));sheet.save(P/f'compact-{view}-{start:02d}.jpg',quality=95)
 subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-frames:v','31','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(P/f'comparison-{view}.mp4')],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(P/f'comparison-{view}.mp4'),'-filter_complex','fps=6,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(P/f'comparison-{view}.gif')],check=True)
 subprocess.run(['ffmpeg','-v','error','-i',str(P/f'comparison-{view}.mp4'),'-f','null','-'],check=True)
Image.open(P/'comparison-x-frames/0030.png').save(P/'comparison-still.png')
print('All comparisons packaged; movies fully decoded.')
