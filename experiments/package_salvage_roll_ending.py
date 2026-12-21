"""Full source comparison and matched-camera ending before/after at native timing."""
from pathlib import Path
import subprocess
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'experiments/out/salvage_sam_roll';O=ROOT/'experiments/out/salvage_sam_roll_end_bounded';font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
full=O/'comparison-frames';tail=O/'ending-comparison-frames';full.mkdir(exist_ok=True);tail.mkdir(exist_ok=True)
selected=[96,102,106,110,114,122,128,144];sheet=Image.new('RGB',(1024,len(selected)*576))
for i in range(145):
 frame=Image.open(B/'comparison-frames'/f'{i:04d}.png').copy();draw=ImageDraw.Draw(frame)
 for row,view in enumerate(['side','other']):
  frame.paste(Image.open(O/('adapted_'+view)/f'{i:04d}.png').resize((512,288),Image.Resampling.LANCZOS),(1024,row*320+32));draw.rectangle((1024,row*320,1535,row*320+31),fill='#202733');draw.text((1032,row*320+6),'Salvage | bounded ending cleanup',font=font,fill='white')
 frame.save(full/f'{i:04d}.png')
 if i>=96:
  f=Image.new('RGB',(1024,640),'#202733');d=ImageDraw.Draw(f)
  for row,view in enumerate(['side','other']):
   for col,folder,label in [(0,B,'Before'),(1,O,'Ending cleanup')]:
    f.paste(Image.open(folder/('adapted_'+view)/f'{i:04d}.png').resize((512,288),Image.Resampling.LANCZOS),(col*512,row*320+32));d.text((col*512+8,row*320+6),f'{label} | {i/24:.2f}s | {view}',font=font,fill='white')
  f.save(tail/f'{i-96:04d}.png')
  if i in selected:sheet.paste(f.resize((1024,576)),(0,selected.index(i)*576))
sheet.save(O/'ending-comparison.jpg',quality=93)
for folder,name,fps in [(full,'comparison',24),(tail,'ending-comparison',24),(tail,'ending-comparison-half-speed',12)]:
 subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/(name+'.mp4'))],check=True)
