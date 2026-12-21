"""Before/after of generated-skin repair on both fixed review cameras."""
from pathlib import Path
import subprocess
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh/skintokens';OLD=BASE/'fit';NEW=BASE/'paw_binding/refit';OUT=NEW/'comparison-frames';OUT.mkdir(exist_ok=True)
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
for i in range(31):
 im=Image.new('RGB',(1440,1280),(237,241,246));d=ImageDraw.Draw(im);d.text((15,12),'BEFORE / ORIGINAL SKINTOKENS WEIGHTS',font=font,fill=(20,35,50));d.text((735,12),'CORRECTED WEIGHTS + MOTION REFIT',font=font,fill=(20,35,50))
 for row,view in enumerate(['front_left','front_right']):
  for col,folder in enumerate([OLD,NEW]):im.paste(Image.open(folder/f'skeletal-{view}'/f'{i:04d}.png'),(col*720,50+row*600))
 d.text((15,1255),f'{i/8:.3f}s | Same SkinTokens skeleton, original mesh/material | 8 fps; repeated for inspection, not a seamless loop',font=small,fill=(30,45,55));im.save(OUT/f'{i:04d}.png')
subprocess.run(['ffmpeg','-y','-v','error','-framerate','8','-i',str(OUT/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(NEW/'comparison.mp4')],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(NEW/'comparison.mp4'),'-filter_complex','fps=8,scale=1080:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(NEW/'comparison.gif')],check=True)
for chunk in range(3):
 ids=range(chunk*11,min(31,(chunk+1)*11));sheet=Image.new('RGB',(1440,260*((len(ids)+2)//3)),(237,241,246))
 for j,i in enumerate(ids):
  tile=Image.new('RGB',(480,260),(237,241,246));d=ImageDraw.Draw(tile);d.text((6,3),f'Frame {i} / {i/8:.3f}s',font=small,fill='black')
  for k,view in enumerate(['front_left','front_right']):tile.paste(Image.open(NEW/f'skeletal-{view}'/f'{i:04d}.png').resize((240,200)),(k*240,30))
  sheet.paste(tile,(j%3*480,j//3*260))
 sheet.save(NEW/f'review-{chunk}.jpg',quality=94)
