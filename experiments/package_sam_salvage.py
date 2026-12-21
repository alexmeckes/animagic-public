"""Native-time source/human/Salvage comparison and preserved transfer baseline."""
from pathlib import Path
import subprocess,sys,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/salvage_sam_fall';SOURCE=ROOT/'experiments/out/sam_body4d/human-fall/source-frames'
if '--roll' in sys.argv:OUT=ROOT/'experiments/out/salvage_sam_roll';SOURCE=ROOT/'experiments/out/sam_body4d/human-roll/source-frames'
if '--jump-turn' in sys.argv:OUT=ROOT/'experiments/out/salvage_sam_jump_turn';SOURCE=ROOT/'experiments/out/sam_body4d/human-jump-turn/source-frames'
T=len(np.load(OUT/'fall.npz')['R'])
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
for variant in ['comparison','transfer-before-after']:
 folder=OUT/(variant+'-frames');folder.mkdir(exist_ok=True);chosen=[0,24,48,62,64,76,96,143] if '--roll' not in sys.argv and '--jump-turn' not in sys.argv else np.linspace(0,T-1,8).round().astype(int).tolist();sheet=Image.new('RGB',(1152,len(chosen)*480),'white')
 for i in range(T):
  frame=Image.new('RGB',(1536,640),'#202733');draw=ImageDraw.Draw(frame)
  for row,view in enumerate(['side','other']):
   if variant=='comparison':
    paths=[SOURCE/f'{i:04d}.jpg',OUT/('human_'+view)/f'{i:04d}.png',OUT/('adapted_'+view)/f'{i:04d}.png'];titles=[f'AI source | {i/24:.2f}s','Recovered human','Salvage - same motion, target proportions']
   else:
    paths=[SOURCE/f'{i:04d}.jpg',OUT/('raw_'+view)/f'{i:04d}.png',OUT/('adapted_'+view)/f'{i:04d}.png'];titles=[f'AI source | {i/24:.2f}s','Direct transfer','Target floor correction']
   for col,(path,title) in enumerate(zip(paths,titles)):
    frame.paste(Image.open(path).resize((512,288),Image.Resampling.LANCZOS),(col*512,row*320+32));draw.text((col*512+8,row*320+6),title,font=font,fill='white')
  frame.save(folder/f'{i:04d}.png')
  if i in chosen:sheet.paste(frame.resize((1152,480),Image.Resampling.LANCZOS),(0,chosen.index(i)*480))
 sheet.save(OUT/(variant+'.jpg'),quality=94)
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(OUT/(variant+'.mp4'))],check=True)
