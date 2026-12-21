"""Matched-frame native-time comparisons; no visual retiming or per-frame reframing."""
from pathlib import Path
import json,subprocess,argparse
from PIL import Image,ImageDraw,ImageFont
BASE=Path(__file__).resolve().parents[1]/'experiments/out/sam_body4d'
p=argparse.ArgumentParser();p.add_argument('case',choices=['roll','fall']);args=p.parse_args()
if args.case=='roll':source=BASE/'human-roll';out=BASE/'human-roll-trajectory-bounded';before=source/'output'
else:source=BASE/'human-fall-root';out=BASE/'human-roll-trajectory/fall-regression';before=out/'before'
meta=json.loads((source/'input.json').read_text());T=meta['frames'];fps=meta['fps'];folder=out/'comparison-frames';folder.mkdir(exist_ok=True)
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18);selected=[0,35,45,60,84,144] if args.case=='roll' else [0,48,64,96,120,143]
sheet=Image.new('RGB',(1152,len(selected)*480),'white')
for i in range(T):
 frame=Image.new('RGB',(1536,640),'#202733');draw=ImageDraw.Draw(frame)
 for row,view in enumerate(['camera_side','orthogonal']):
  paths=[source/'source-frames'/f'{i:04d}.jpg',before/view/f'{i:04d}.png',out/'output'/view/f'{i:04d}.png']
  for col,(path,title) in enumerate(zip(paths,[f'Source | {i/fps:.2f}s',f'Before | {view.replace("_"," ")}', 'Position solve | poses unchanged'])):
   frame.paste(Image.open(path).resize((512,288)),(512*col,320*row+32));draw.text((512*col+8,320*row+6),title,font=font,fill='white')
 frame.save(folder/f'{i:04d}.png')
 if i in selected:sheet.paste(frame.resize((1152,480)),(0,selected.index(i)*480))
sheet.save(out/'comparison.jpg',quality=94)
subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(out/'comparison.mp4')],check=True)
