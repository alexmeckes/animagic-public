"""Native source/body/target comparison and repeating game playback preview."""
from pathlib import Path
import argparse,json,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('action');a=p.parse_args();O=ROOT/'experiments/out/salvage_sam_game_suite'/a.action;S=ROOT/'experiments/out/sam_body4d'/('human-suite-'+a.action);meta=json.loads((S/'input.json').read_text());font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18);folder=O/'comparison-frames';folder.mkdir(exist_ok=True)
 for i in range(meta['frames']):
  frame=Image.new('RGB',(1536,640),'#202733');d=ImageDraw.Draw(frame)
  for row,(view,human) in enumerate([('side','camera_side'),('other','orthogonal')]):
   for col,(p,title) in enumerate([(S/'source-frames'/f'{i:04d}.jpg',f'{a.action.title()} source | {i/24:.2f}s'),(S/'output'/human/f'{i:04d}.png','Recovered human'),(O/('full_'+view)/f'{i:04d}.png','Salvage - full first output')]):
    frame.paste(Image.open(p).resize((512,288)),(col*512,row*320+32));d.text((col*512+6,row*320+6),title,font=font,fill='white')
  frame.save(folder/f'{i:04d}.png')
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/'comparison.mp4')],check=True)
 z=np.load(O/'animation.npz');T=len(z['R']);loop=a.action in ['walk','run'];count=(T-1)*4 if loop else T;folder=O/'playback-frames';folder.mkdir(exist_ok=True)
 for i in range(count):
  idx=i%(T-1) if loop else i;frame=Image.new('RGB',(1280,392),'#202733');d=ImageDraw.Draw(frame)
  for col,view in enumerate(['side','other']):frame.paste(Image.open(O/('game_'+view)/f'{idx:04d}.png'),(col*640,32));d.text((col*640+8,6),a.action.title()+(' - repeated loop' if loop else ' - one shot'),font=font,fill='white')
  frame.save(folder/f'{i:04d}.png')
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/'playback.mp4')],check=True)
 indices=np.linspace(0,meta['frames']-1,10).round().astype(int);sheet=Image.new('RGB',(1152,480*len(indices)))
 for n,i in enumerate(indices):sheet.paste(Image.open(O/'comparison-frames'/f'{i:04d}.png').resize((1152,480)),(0,n*480))
 sheet.save(O/'review.jpg',quality=92)
if __name__=='__main__':main()
