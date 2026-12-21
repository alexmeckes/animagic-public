import cv2,numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parents[1];out=root/'experiments/out/salvage_walk_contact_fit';out.mkdir(exist_ok=True)
assert not (out/'observations-draft.json').exists(), 'Preserve existing observations'
cap=cv2.VideoCapture(str(root/'experiments/out/salvage_walk_first/reference.mp4'));ims=[]
while True:
 ok,bgr=cap.read()
 if not ok:break
 ims.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
obs=[];canvas=Image.new('RGB',(1280,960),'white')
for t,f in enumerate((np.arange(64)*120/64).astype(int)):
 rgb=ims[f];hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);im=Image.fromarray(rgb);d=ImageDraw.Draw(im)
 for side,(lo,hi) in enumerate([(0,16),(82,104)]):
  mask=((hsv[:,:,0]>=lo)&(hsv[:,:,0]<=hi)&(hsv[:,:,1]>=70)&(hsv[:,:,2]>=65)).astype('uint8');mask[:520]=0;mask[700:]=0
  mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));n,lab,stats,cent=cv2.connectedComponentsWithStats(mask)
  ids=[i for i in range(1,n)if stats[i,4]>180]
  if not ids:continue
  i=max(ids,key=lambda i:cent[i,1]) if side==0 else max(ids,key=lambda i:stats[i,4])
  x,y=cent[i];obs.append(dict(frame=t,source_frame=int(f),side=side,uv=[float(x),float(y)],area=int(stats[i,4]),split='heldout'if t%4==2 else'fit'));d.ellipse((x-10,y-10,x+10,y+10),outline=['red','blue'][side],width=4);d.text((x+10,y),['L','R'][side],fill='black')
 if t%4==0:
  k=t//4;small=im.crop((400,390,850,695)).resize((320,220));ImageDraw.Draw(small).text((2,2),f'source {f}',fill='black');canvas.paste(small,((k%4)*320,(k//4)*240))
canvas.save(out/'toe-observations.jpg');(out/'observations-draft.json').write_text(json.dumps(obs,indent=2)+'\n');print('coverage',*[sum(o['side']==s for o in obs)for s in[0,1]])
