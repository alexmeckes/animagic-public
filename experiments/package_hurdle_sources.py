"""Side-by-side failed prompt-only source and end-conditioned revision."""
from pathlib import Path
import cv2,subprocess,json
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];A=ROOT/'experiments/out/dog_actionmesh_hurdle';B=ROOT/'experiments/out/dog_actionmesh_hurdle_endframe';OUT=B/'source-comparison-frames';OUT.mkdir(exist_ok=True)
caps=[cv2.VideoCapture(str(p/'source.mp4')) for p in [A,B]];font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
for i in range(121):
 image=Image.new('RGB',(1440,570),(235,240,246));d=ImageDraw.Draw(image)
 for k,cap in enumerate(caps):
  ok,bgr=cap.read();assert ok;panel=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));panel=ImageOps.contain(panel,(720,470));image.paste(panel,(k*720+(720-panel.width)//2,48+(470-panel.height)//2))
 d.text((16,12),'FIRST SOURCE: failed forward crossing',font=font,fill=(120,35,30));d.text((736,12),'END-FRAME REVISION: crossing recovered',font=font,fill=(25,60,100));d.text((16,536),f'{i/24:.3f}s | Generated source videos only; right clip still has approach/settling limitations.',font=small,fill=(20,35,50));image.save(OUT/f'{i:04d}.png')
for cap in caps:cap.release()
subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(OUT/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(B/'source-comparison.mp4')],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(B/'source-comparison.mp4'),'-filter_complex','fps=12,scale=1080:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(B/'source-comparison.gif')],check=True)
