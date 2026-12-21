"""Source, dense original surface, and the same repaired skeleton on a new action."""
from pathlib import Path
import json,subprocess,cv2
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_jump';PRE=BASE/'preview24';FIT=BASE/'skeletal/fit';NEW=BASE/'articulated_paws/fit';OUT=NEW/'comparison-frames';OUT.mkdir(exist_ok=True);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',16)
cap=cv2.VideoCapture(str(BASE/'source.mp4'));assert cap.get(cv2.CAP_PROP_FPS)==24
for i in range(121):
 ok,bgr=cap.read();assert ok;source=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));im=Image.new('RGB',(1440,900),(237,241,246));d=ImageDraw.Draw(im)
 for x,t in [(10,'AI JUMP VIDEO'),(490,'BEFORE: PAW CURL'),(970,'AFTER: FIRMER PAWS + LIMITS')]:d.text((x,12),t,font=font,fill=(20,35,50))
 for row,view in enumerate(['front_left','front_right']):
  for col,panel in enumerate([source,Image.open(PRE/f'skeletal-{view}'/f'{i:04d}.png'),Image.open(NEW/'preview24'/f'skeletal-{view}'/f'{i:04d}.png')]):
   panel=ImageOps.contain(panel,(480,400));im.paste(panel,(col*480+(480-panel.width)//2,50+row*410+(400-panel.height)//2))
 d.text((10,877),f'{i/24:.3f}s | 24fps playback from31 recovered poses | Two model views; same single source repeated | Same31-bone rig; local paw repair; remaining ankle strain',font=small,fill=(35,45,55));im.save(OUT/f'{i:04d}.png')
cap.release()
subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(OUT/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(NEW/'comparison.mp4')],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(NEW/'comparison.mp4'),'-filter_complex','fps=12,scale=1080:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(NEW/'comparison.gif')],check=True)
