"""Bidirectional flow between reviewed anchors; ambiguous intermediate points are excluded."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parents[1]/'experiments/out/spider_walk_v2';O=P/'video-guided';a=np.load(O/'observations-probe.npz');cap=cv2.VideoCapture(str(P/'source.mp4'));gray=[]
while True:
 ok,f=cap.read()
 if not ok:break
 gray.append(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY))
cap.release();F=len(gray);xy=np.zeros((F,24,2));weight=np.zeros((F,24));disagreement=np.full((F,24),np.nan)
def track(start,end,points):
 output=[points.astype('float32')];good=[np.ones(24,bool)];step=1 if end>start else -1
 for i in range(start,end,step):
  p=output[-1].reshape(-1,1,2);q,st,_=cv2.calcOpticalFlowPyrLK(gray[i],gray[i+step],p,None,winSize=(31,31),maxLevel=3,criteria=(3,40,.01));back,bst,_=cv2.calcOpticalFlowPyrLK(gray[i+step],gray[i],q,None,winSize=(31,31),maxLevel=3,criteria=(3,40,.01));fb=np.linalg.norm(back[:,0]-p[:,0],axis=1);output.append(q[:,0]);good.append(good[-1]&(st[:,0]>0)&(bst[:,0]>0)&(fb<2.5))
 return np.array(output),np.array(good)
for i in range(len(a['frames'])-1):
 start,end=(a['frames'][i:i+2]*4).astype(int);fw,fg=track(start,end,a['xy'][i]);bw,bg=track(end,start,a['xy'][i+1]);bw=bw[::-1];bg=bg[::-1];dist=np.linalg.norm(fw-bw,axis=-1);t=np.linspace(0,1,end-start+1)[:,None,None];xy[start:end+1]=(1-t)*fw+t*bw;weight[start:end+1]=(fg&bg&(dist<12))*np.minimum(a['weights'][i],a['weights'][i+1])[None];disagreement[start:end+1]=dist
for i,f in enumerate(a['frames']):xy[f*4]=a['xy'][i];weight[f*4]=a['weights'][i];disagreement[f*4]=0
np.savez_compressed(O/'observations-full.npz',xy=xy[::4],weights=weight[::4],frames=np.arange(31),joints=a['joints'],names=a['names'],kinds=a['kinds'],A=a['A'],offset=a['offset'],flow_disagreement=disagreement[::4])
(O/'anchored-track-review.json').write_text(json.dumps(dict(method='Forward and reverse native24fps LK from reviewed sparse anchors. Accept intermediate points only when both pathwise forward/back checks pass2.5px and independent anchor tracks agree within12px. Unknown points have zero weight; no interpolation is represented as observed.',anchor_frames=a['frames'].tolist(),valid_markers=(weight[::4]>0).sum(1).tolist(),limits=['Assisted tracking, not standalone automatic annotation.','Consistent flows can still follow the wrong feature; inspect intermediate samples.']),indent=2)+'\n')
for f in [4,10,16,23,28]:
 im=Image.open(P/f'source-frames/{f:04d}.png').convert('RGB').resize((720,720));d=ImageDraw.Draw(im)
 for j,(x,y) in enumerate(xy[f*4]*.5):
  if weight[f*4,j]>0:d.ellipse((x-3,y-3,x+3,y+3),fill=(0,220,240));d.text((x+4,y),str(j),fill='black')
 im.save(O/f'anchored-track-{f:02d}.jpg')
print('Valid markers:',(weight[::4]>0).sum(1).tolist())
