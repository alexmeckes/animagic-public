"""Readable source / actual bones / actual skinned mesh comparison."""
from pathlib import Path
import json,subprocess,sys
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_structure'
if '--orientation' in sys.argv:P=P/'orientation'
def font(n,b=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',n)
def paste(im,path,box):
 a=Image.open(path).convert('RGBA');a.thumbnail(box[2:],Image.Resampling.LANCZOS);im.paste(a,(box[0]+(box[2]-a.width)//2,box[1]+(box[3]-a.height)//2),a)
bones=json.loads((P/'skeleton-projections.json').read_text());marks=json.loads((P/'projected-markers.json').read_text())
for view in ['source','opposite','quarter']:
 for slow in [False,True]:
  folder=P/f'comparison-{view}{"-slow" if slow else ""}-frames';folder.mkdir(exist_ok=False)
  for j,i in enumerate(range(15,20)):
   im=Image.new('RGB',(1800,750),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,1800,95),fill='#152a3e')
   d.text((25,13),'Skeleton-guided recovery: five difficult poses',font=font(35,True),fill='white')
   d.text((25,60),'Existing SkinTokens rig + reviewed source landmarks + independent 3D pose evidence',font=font(25),fill='#c6d7e6')
   labels=[('AI VIDEO','Original source sample'),('ACTUAL DRIVING SKELETON','X-ray overlay on the exported skin'),('ORIGINAL RIGGED MESH','Same exported skin, unobscured')]
   for k,(title,sub) in enumerate(labels):
    x=k*600+10;d.rounded_rectangle((x,110,x+580,650),radius=12,fill='#f8fafc');d.text((x+12,125),title,font=font(27,True),fill='#18314b');d.text((x+12,165),sub,font=font(23),fill='#52687d')
    if k==0:path=P/f'source_frames/{i:04d}.png'
    else:path=P/f'render-{view}/{i:04d}.png'
    a=Image.open(path).convert('RGBA')
    if k==1:
     z=ImageDraw.Draw(a)
     lookup={b['name']:b for b in bones[view][str(i)]}
     for b in lookup.values():
      if b['parent']:
       p0=lookup[b['parent']]['endpoints'][0];p1=b['endpoints'][0];z.line((*p0,*p1),fill='#102638',width=10);z.line((*p0,*p1),fill='#4af0ec',width=5)
      x0,y0=b['endpoints'][0];z.ellipse((x0-5,y0-5,x0+5,y0+5),fill='#ffdb64')
    a.thumbnail((570,450),Image.Resampling.LANCZOS);im.paste(a,(x+(580-a.width)//2,207+(450-a.height)//2),a)
   speed='3x SLOW; repeats for inspection' if slow else 'Native 6fps sample playback'
   d.text((25,672),f'{speed} | source frame {i}, {i/6:.2f}s | only frames15-19; not a completed animation loop',font=font(24),fill='#18314b')
   d.text((25,715),'Agent-annotated feasibility test. 31 bones, unchanged weights. Contacts and engine playback are unqualified.',font=font(23),fill='#755331')
   im.save(folder/f'{j:04d}.png')
  suffix='-slow' if slow else '';movie=P/f'comparison-{view}{suffix}.mp4'
  subprocess.run(['ffmpeg','-v','error','-y','-framerate','2' if slow else '6','-i',str(folder/'%04d.png'),'-frames:v','5','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(movie)],check=True)
  if slow:subprocess.run(['ffmpeg','-v','error','-y','-i',str(movie),'-filter_complex','scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(P/f'comparison-{view}-slow.gif')],check=True)
 sheet=Image.new('RGB',(1800,5*330),'#e7edf4');sd=ImageDraw.Draw(sheet)
 for j,i in enumerate(range(15,20)):
  sd.text((10,j*330+5),f'Frame {i} | source / actual skeleton-driven mesh ({view}) / prior dense tracker (fixed original minus_x view)',font=font(23),fill='#18314b')
  for k,path in enumerate([P/f'source_frames/{i:04d}.png',P/f'render-{view}/{i:04d}.png',P/f'previous/render-candidate-minus_x/{i:04d}.png']):paste(sheet,path,(k*600,j*330+35,590,290))
 sheet.save(P/f'review-{view}.jpg',quality=95)
# Evidence overlays: circles are source observations; crosses are fitted projections.
out=Image.new('RGB',(1800,370),'#e7edf4');d=ImageDraw.Draw(out)
for j,f in enumerate(range(15,20)):
 a=Image.open(P/f'source_frames/{f:04d}.png').convert('RGBA');dr=ImageDraw.Draw(a)
 for k,n in enumerate(marks['names']):
  if marks['weights'][j][k]==0:continue
  x,y=marks['source'][j][k];dr.ellipse((x-10,y-10,x+10,y+10),outline='#47eced',width=4)
  x,y=marks['points'][j][k];dr.line((x-9,y-9,x+9,y+9),fill='#fc445a',width=4);dr.line((x-9,y+9,x+9,y-9),fill='#fc445a',width=4)
 a.thumbnail((360,300));out.paste(a,(j*360,50),a);d.text((j*360+5,10),f'Frame{f}: circles=target, crosses=fit',font=font(16),fill='black')
out.save(P/'source-landmark-fit.jpg',quality=95)
print('Packaged actual GLB playback, bones and evidence.')
