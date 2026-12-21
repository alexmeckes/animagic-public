"""Native-time comparison of the bounded opening cleanup and readable human."""
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'experiments/out/salvage_sam_jump_turn';O=ROOT/'experiments/out/salvage_sam_jump_opening_cleanup'
S=ROOT/'experiments/out/sam_body4d/human-jump-turn/source-frames'
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
T=len(np.load(O/'animation.npz')['R'])
for variant,count in [('comparison',T),('opening-before-after',75)]:
 folder=O/(variant+'-frames');folder.mkdir(exist_ok=True)
 for i in range(count):
  frame=Image.new('RGB',(1536,640),'#202733');d=ImageDraw.Draw(frame)
  for row,view in enumerate(['side','other']):
   if variant=='comparison':
    paths=[S/f'{i:04d}.jpg',O/('human_'+view)/f'{i:04d}.png',O/('adapted_'+view)/f'{i:04d}.png'];titles=[f'AI source | {i/24:.2f}s','Recovered human','Salvage - opening smoothed']
   else:
    paths=[S/f'{i:04d}.jpg',B/('adapted_'+view)/f'{i:04d}.png',O/('adapted_'+view)/f'{i:04d}.png'];titles=[f'AI source | {i/24:.2f}s','Before','After - opening smoothed']
   for col,(p,title) in enumerate(zip(paths,titles)):
    frame.paste(Image.open(p).resize((512,288),Image.Resampling.LANCZOS),(col*512,row*320+32));d.text((col*512+8,row*320+6),title,font=font,fill='white')
  frame.save(folder/f'{i:04d}.png')
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/(variant+'.mp4'))],check=True)
# Dense target before/after samples for visual review, including blend-out boundary.
chosen=[12,13,57,59,60,61,62,64,68,71,72,88,144]
sheet=Image.new('RGB',(1280,len(chosen)*205),'#202733');d=ImageDraw.Draw(sheet)
for row,i in enumerate(chosen):
 for col,(base,view) in enumerate([(B,'side'),(O,'side'),(B,'other'),(O,'other')]):
  sheet.paste(Image.open(base/('adapted_'+view)/f'{i:04d}.png').resize((320,180)),(col*320,row*205+25))
  d.text((col*320+4,row*205+3),f'{i}: {"before" if base==B else "after"} {view}',font=font,fill='white')
sheet.save(O/'opening-review.jpg',quality=94)
