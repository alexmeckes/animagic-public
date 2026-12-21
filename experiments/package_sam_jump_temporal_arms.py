"""Show the one failed temporal-arm trial without replacing the current preview."""
from pathlib import Path
import numpy as np,subprocess
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'experiments/out/salvage_sam_jump_opening_cleanup';O=ROOT/'experiments/out/salvage_sam_jump_temporal_arms';S=ROOT/'experiments/out/sam_body4d/human-jump-turn/source-frames'
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18);folder=O/'comparison-frames';folder.mkdir(exist_ok=True)
T=len(np.load(O/'animation.npz')['R'])
for i in range(T):
 frame=Image.new('RGB',(1536,640),'#202733');d=ImageDraw.Draw(frame)
 for row,view in enumerate(['side','other']):
  for col,(p,label) in enumerate([(S/f'{i:04d}.jpg',f'Source | {i/24:.2f}s'),(B/('adapted_'+view)/f'{i:04d}.png','Previous opening cleanup'),(O/('adapted_'+view)/f'{i:04d}.png','Temporal arms - fidelity checks FAILED')]):
   frame.paste(Image.open(p).resize((512,288),Image.Resampling.LANCZOS),(col*512,row*320+32));d.text((col*512+7,row*320+6),label,font=font,fill='white')
 frame.save(folder/f'{i:04d}.png')
subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/'comparison.mp4')],check=True)
indices=[13,59,61,64,72,74,77,80,85,95,114,144];sheet=Image.new('RGB',(1152,len(indices)*240),'#202733')
for row,i in enumerate(indices):
 # Source and both target variants from the other angle.
 im=Image.open(folder/f'{i:04d}.png').crop((0,320,1536,640));sheet.paste(im.resize((1152,240)),(0,row*240))
sheet.save(O/'review.jpg',quality=94)
