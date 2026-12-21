"""Extract complete native RGB review sheets before any paid recovery."""
from pathlib import Path
import cv2,json,hashlib
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_endframe'
cap=cv2.VideoCapture(str(OUT/'source.mp4'));fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));assert fps==24 and count==121
frames=[]
while True:
 ok,bgr=cap.read()
 if not ok:break
 frames.append(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
cap.release();assert len(frames)==count
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
for start in range(0,count,25):
 ids=list(range(start,min(start+25,count)));im=Image.new('RGB',(1600,240*((len(ids)+4)//5)),(230,235,242));d=ImageDraw.Draw(im)
 for j,i in enumerate(ids):
  rgb=frames[i].copy();rgb.thumbnail((320,210));x=j%5*320;y=j//5*240;im.paste(rgb,(x+(320-rgb.width)//2,y+28));d.text((x+5,y+4),f'{i} | {i/fps:.3f}s',font=font,fill='black')
 im.save(OUT/f'source-native-{start//25}.jpg',quality=95)
(OUT/'native-source-review-index.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256((OUT/'source.mp4').read_bytes()).hexdigest(),fps=fps,frames=count,sheets={f'source-native-{n}.jpg':list(range(n*25,min(n*25+25,count))) for n in range(5)},method='Ordered native-frame sheets; full source sampled, no real-time playback claim'),indent=2)+'\n')
