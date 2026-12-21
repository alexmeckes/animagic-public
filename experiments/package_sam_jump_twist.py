"""Current source/human/target preview and fixed-view twist before/after."""
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'experiments/out/salvage_sam_jump_opening_cleanup';O=ROOT/'experiments/out/salvage_sam_jump_twist_continuity';S=ROOT/'experiments/out/sam_body4d/human-jump-turn/source-frames';font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
T=len(np.load(O/'animation.npz')['R'])
for variant in ['comparison','before-after']:
 folder=O/(variant+'-frames');folder.mkdir(exist_ok=True)
 for i in range(T):
  frame=Image.new('RGB',(1536,640),'#202733');d=ImageDraw.Draw(frame)
  for row,view in enumerate(['side','other']):
   middle=B/('human_'+view if variant=='comparison' else 'adapted_'+view)/f'{i:04d}.png'
   paths=[S/f'{i:04d}.jpg',middle,O/('adapted_'+view)/f'{i:04d}.png'];titles=[f'Source | {i/24:.2f}s','Recovered human' if variant=='comparison' else 'Before - opening cleanup','Salvage - stabilized forearm twist']
   for col,(p,label) in enumerate(zip(paths,titles)):
    frame.paste(Image.open(p).resize((512,288),Image.Resampling.LANCZOS),(col*512,row*320+32));d.text((col*512+7,row*320+6),label,font=font,fill='white')
  frame.save(folder/f'{i:04d}.png')
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/(variant+'.mp4'))],check=True)
# Two-view skin/pose review at high-change and source action samples.
indices=[0,13,59,61,72,76,78,79,80,85,95,114,144];sheet=Image.new('RGB',(1280,len(indices)*205),'#202733');d=ImageDraw.Draw(sheet)
for row,i in enumerate(indices):
 for col,(base,view) in enumerate([(B,'side'),(O,'side'),(B,'other'),(O,'other')]):
  sheet.paste(Image.open(base/('adapted_'+view)/f'{i:04d}.png').resize((320,180)),(col*320,row*205+25));d.text((col*320+4,row*205+3),f'{i}: {"before" if base==B else "after"} {view}',font=font,fill='white')
sheet.save(O/'review.jpg',quality=94)
