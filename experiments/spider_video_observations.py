"""Track existing rig projections through source pixels; confidence is explicit."""
from pathlib import Path
import sys,json,hashlib
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
P=R/'experiments/out/spider_walk_v2';O=P/'video-guided';O.mkdir(exist_ok=True)
r=load_rig(P/'skintokens/calibrated/reimported-rig.npz');camera=json.loads((P/'source-camera.json').read_text());inv=np.linalg.inv(camera['matrix']);scale=1024/camera['ortho_scale'];A=inv[:2,:3]*np.array([[1],[-1]])*scale;offset=(inv[:2,3]*[1,-1])*scale+512;offset+=A@np.array(camera['model_translation'])
names=[];joints=[];kinds=[]
for root in [27,31,35,39,11,15,19,23]:
 for kind,d in [('knee',1),('ankle',2),('foot',3)]:names.append(f'leg{root}_{kind}');joints.append(r.bone_names.index(f'bone_{root+d}'));kinds.append(kind)
points=r.heads[joints];initial=points@A.T+offset
cap=cv2.VideoCapture(str(P/'source.mp4'));images=[]
while True:
 ok,bgr=cap.read()
 if not ok:break
 images.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
cap.release();h,w=images[0].shape[:2];A*=w/1024;offset*=w/1024;initial*=w/1024
gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in images];tracks=[initial.astype(np.float32)];valid=[np.ones(len(initial),bool)];errors=[np.zeros(len(initial))]
for i in range(1,len(images)):
 prev=tracks[-1].reshape(-1,1,2);nxt,st,err=cv2.calcOpticalFlowPyrLK(gray[i-1],gray[i],prev,None,winSize=(31,31),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01));back,bst,_=cv2.calcOpticalFlowPyrLK(gray[i],gray[i-1],nxt,None,winSize=(31,31),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01));fb=np.linalg.norm(back[:,0]-prev[:,0],axis=1);good=(st[:,0]>0)&(bst[:,0]>0)&(fb<2.5);tracks.append(nxt[:,0]);valid.append(good&valid[-1]);errors.append(fb)
tracks=np.array(tracks);valid=np.array(valid);errors=np.array(errors)
np.savez_compressed(O/'observations-lk.npz',xy=tracks[::4],valid=valid[::4],fb=errors[::4],names=names,joints=joints,kinds=kinds,A=A,offset=offset,frames=np.arange(31),initial=initial)
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',15)
for i in [0,8,13,20,25,30]:
 im=Image.fromarray(images[i*4]);d=ImageDraw.Draw(im)
 for j,(x,y) in enumerate(tracks[i*4]):
  color=(30,230,250) if valid[i*4,j] else (255,20,80);d.ellipse((x-4,y-4,x+4,y+4),fill=color);d.text((x+5,y-5),str(j),fill=color,font=font)
 im.save(O/f'observations-{i:02d}.jpg')
(O/'observation-method.json').write_text(json.dumps(dict(method='Pyramidal Lucas-Kanade at native24fps seeded by saved static-mesh camera and existing rig joints. Forward/backward threshold2.5px with persistent rejection; no detector or manual repicking.',source_size=[w,h],names=names,joints=joints,kinds=kinds,valid_counts=valid[::4].sum(1).tolist(),limitations=['Forward/backward consistency alone cannot establish landmark identity.','Camera is from rendered reference; AI video must be checked for drift.','Rig pivots are inferred centers and may differ from visible joint centers.'],source_sha256=hashlib.sha256((P/'source.mp4').read_bytes()).hexdigest()),indent=2)+'\n')
print('Valid markers per sampled frame:',valid[::4].sum(1).tolist())
