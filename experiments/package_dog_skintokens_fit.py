"""Dense versus real skeletal playback, plus visible-bone inspection overlay."""
from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];FIT=ROOT/'experiments/out/dog_actionmesh/skintokens/fit';folder=FIT/'comparison-frames';folder.mkdir(exist_ok=True);overlay=FIT/'bone-overlay';overlay.mkdir(exist_ok=True)
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17);proj=json.loads((FIT/'skeleton-projections.json').read_text())
for i in range(31):
 im=Image.new('RGB',(1200,1080),(237,241,246));d=ImageDraw.Draw(im);d.text((15,12),'DENSE MORPH REFERENCE',font=font,fill=(20,35,50));d.text((615,12),'SKINTOKENS SKELETON + SKIN',font=font,fill=(20,35,50))
 for row,view in enumerate(['front_left','front_right']):
  for col,actor in enumerate(['dense','skeletal']):im.paste(Image.open(FIT/f'{actor}-{view}'/f'{i:04d}.png').resize((600,500)),(col*600,50+row*500))
 d.text((15,1055),f'{i/8:.3f}s | Same recovered motion target; both sides shown | Repeats for inspection, not a seamless loop',font=small,fill=(35,45,55));im.save(folder/f'{i:04d}.png')
 p=Image.open(FIT/'skeletal-front_left'/f'{i:04d}.png').convert('RGB');d=ImageDraw.Draw(p)
 for a,b in proj['front_left'][i]:
  d.line([tuple(a),tuple(b)],fill=(20,50,75),width=7);d.line([tuple(a),tuple(b)],fill=(75,245,225),width=3);x,y=a;d.ellipse((x-4,y-4,x+4,y+4),fill=(255,225,60))
 d.text((10,10),'SkinTokens joint hierarchy (shown through mesh)',font=small,fill=(20,35,50));p.save(overlay/f'{i:04d}.png')
for sub,name in [(folder,'comparison'),(overlay,'bone-overlay')]:
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','8','-i',str(sub/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(FIT/f'{name}.mp4')],check=True)
 subprocess.run(['ffmpeg','-y','-v','error','-i',str(FIT/f'{name}.mp4'),'-filter_complex','fps=8,scale=960:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(FIT/f'{name}.gif')],check=True)
for chunk in range(3):
 ids=range(chunk*11,min(31,(chunk+1)*11));sheet=Image.new('RGB',(1440,260*((len(ids)+2)//3)),(237,241,246))
 for j,i in enumerate(ids):
  tile=Image.new('RGB',(480,260),(237,241,246));d=ImageDraw.Draw(tile);d.text((6,3),f'Frame {i} / {i/8:.3f}s',font=small,fill='black')
  for k,view in enumerate(['front_left','front_right']):tile.paste(Image.open(FIT/f'skeletal-{view}'/f'{i:04d}.png').resize((240,200)),(k*240,30))
  sheet.paste(tile,(j%3*480,j//3*260))
 sheet.save(FIT/f'review-{chunk}.jpg',quality=94)
