"""Label the synthetic input and raw/corrected recovered surfaces honestly."""
from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_heading_tracker';CONTROL=ROOT/'experiments/out/dog_actionmesh_rotation_control'
FONT='/System/Library/Fonts/Supplemental/Arial.ttf'
def font(size):return ImageFont.truetype(FONT,size)
measure=json.loads((OUT/'measurements.json').read_text())
frames=OUT/'comparison-frames';frames.mkdir(exist_ok=True)
def place(canvas,path,box):
 im=Image.open(path).convert('RGBA');im.thumbnail((box[2],box[3]),Image.Resampling.LANCZOS)
 canvas.paste(im,(box[0]+(box[2]-im.width)//2,box[1]+(box[3]-im.height)//2),im)
for i,row in enumerate(measure['per_frame']):
 im=Image.new('RGB',(1440,700),'#e7edf4');d=ImageDraw.Draw(im)
 d.rectangle((0,0,1440,96),fill='#142538');d.text((26,19),'Tracking the missing turn from the images',font=font(34),fill='white')
 d.text((26,63),'Same combined clip and recovery. No known angle or separate no-turn clip supplied to the tracker.',font=font(20),fill='#bfd2e7')
 for j,(title,sub,path) in enumerate([
  ('INPUT MOTION','Rendered control — original dog',CONTROL/f'combined/input/{i:04d}.png'),
  ('BEFORE','ActionMesh recovery',OUT/f'baseline-side/{i:04d}.png'),
  ('AFTER','Same recovery + estimated turn',OUT/f'candidate-side/{i:04d}.png')]):
  x=12+j*476;d.rounded_rectangle((x,110,x+464,599),radius=14,fill='#f8fafc')
  d.text((x+18,126),title,font=font(25),fill='#162c43');d.text((x+18,160),sub,font=font(21),fill='#40546b')
  place(im,path,(x+8,209,448,350))
  value=[f'Known turn: {row["truth_yaw"]:.1f}°','Global turn is largely missing',f'Image estimate: {row["estimated_yaw"]:.1f}°'][j]
  d.text((x+18,565),value,font=font(20),fill='#1b4666')
 d.text((26,617),f'{i/6:4.2f} s   |   Local mesh and paw motion unchanged',font=font(23),fill='#142538')
 d.text((26,656),'Controlled test, not AI footage. Blue outputs are recovered surfaces; no skeleton or game export in this test.',font=font(20),fill='#40546b')
 im.save(frames/f'{i:04d}.png')
im=Image.open(frames/'0023.png');im.save(OUT/'comparison-still.png')
for name in ['baseline','candidate']:
 for view in ['side','opposite']:
  for start in [0,16]:
   sheet=Image.new('RGB',(1200,1040),'#e7edf4');d=ImageDraw.Draw(sheet)
   for k,i in enumerate(range(start,min(start+16,31))):
    x=(k%4)*300;y=(k//4)*260
    place(sheet,OUT/f'{name}-{view}/{i:04d}.png',(x,y+25,300,230));d.text((x+8,y+5),f'{name} / {view} / f{i:02d} / {i/6:.2f}s',font=font(14),fill='#142538')
   sheet.save(OUT/f'review-{name}-{view}-{start:02d}.jpg',quality=90)
subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(frames/'%04d.png'),'-frames:v','31','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'heading-comparison.mp4')],check=True)
subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/'heading-comparison.mp4'),'-filter_complex','fps=6,scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'heading-comparison.gif')],check=True)
subprocess.run(['ffmpeg','-v','error','-i',str(OUT/'heading-comparison.mp4'),'-f','null','-'],check=True)
print('Packaged 31-frame comparison and all-pose opposing-view review sheets.')
