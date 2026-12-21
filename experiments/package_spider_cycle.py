"""Package actual exported loop renders; no synthetic motion substituted."""
from pathlib import Path
import subprocess,json,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE', str(Path(__file__).resolve().parents[1]/'experiments/out/spider_walk_v2/game-walk/smooth')));font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
motion=np.load(P/'fit/motion.npz');expected=round(3*(len(motion['angles'])-1)/float(motion['fps'])*30)
assert all((P/f'engine-render/{i:04d}.png').is_file() for i in range(expected)), 'Wait for complete engine capture before packaging.'
subprocess.run(['ffmpeg','-y','-v','error','-framerate','30','-i',str(P/'engine-render/%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(P/'spider-game-walk.mp4')],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(P/'spider-game-walk.mp4'),'-filter_complex','fps=15,scale=990:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(P/'spider-game-walk.gif')],check=True)
for part,indices in [('cycle',list(range(0,55,5))),('seams',[51,52,53,54,55,56,57,58,106,107,108,109,110,111,112,113])]:
 sheet=Image.new('RGB',(1320,((len(indices)+2)//3)*300),'#1b2634');dr=ImageDraw.Draw(sheet)
 for j,i in enumerate(indices):
  im=Image.open(P/f'engine-render/{i:04d}.png').resize((440,264));x=(j%3)*440;y=(j//3)*300;sheet.paste(im,(x,y+30));dr.text((x+8,y+5),f'{i/30:.3f}s / frame{i}',fill='white',font=font)
 sheet.save(P/f'delivery/engine-{part}-review.jpg')
# Every actual Blender render from opposing views, grouped for review.
for offset in [0,12,24,36]:
 indices=range(offset,min(offset+12,45));sheet=Image.new('RGB',(1440,((len(indices)+2)//3)*225),'#1b2634');dr=ImageDraw.Draw(sheet)
 for j,i in enumerate(indices):
  for k,view in enumerate(['front','back']):
   x=(j%3)*480+k*240;y=(j//3)*225;im=Image.open(P/f'delivery/render-{view}/{i:04d}.png');sheet.paste(ImageOps.contain(im,(240,200)),(x,y+25));dr.text((x+4,y+3),f'{i/24:.2f}s {view}',fill='white',font=font)
 sheet.save(P/f'delivery/poses-{offset:02d}.jpg')
# Separate skeletal x-ray comparison: source segment at matched phase beside true GLB playback.
proj=json.loads((P/'delivery/skeleton-projections.json').read_text());frames=P/'delivery/skeleton-comparison';frames.mkdir(exist_ok=True);source=P.parents[1]/'source.mp4';native=P/'delivery/source-native';native.mkdir(exist_ok=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(source),'-start_number','0',str(native/'%04d.png')],check=True)
for i in range(44):
 c=Image.new('RGB',(1200,590),'#1b2634');dr=ImageDraw.Draw(c);dr.text((18,16),'AI SOURCE / selected stride',fill='white',font=font);dr.text((618,16),'RIGGED LOOP / actual skeleton overlay',fill='white',font=font);a=Image.open(native/f'{64+i:04d}.png');c.paste(ImageOps.pad(a.convert('RGB'),(596,500)),(0,55));b=Image.open(P/f'delivery/render-front/{i:04d}.png').convert('RGB');draw=ImageDraw.Draw(b)
 for link in proj['front'][i]:draw.line([tuple(v) for v in link],fill='#32e2e5',width=2)
 c.paste(b.resize((600,500)),(600,55));dr.text((18,562),'Agent-authored ground contact and loop cleanup on the original SkinTokens rig',fill='#bdcbdc',font=font);c.save(frames/f'{i:04d}.png')
subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(frames/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(P/'spider-loop-source-and-rig.mp4')],check=True)
print('Actual game-loop media and pose/seam review sheets saved.')
