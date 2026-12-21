"""Center all controls on a common canvas; retain exact inverse pixel maps."""
from pathlib import Path
import hashlib,json,tarfile
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_rotation_control'
CASES=['articulation','rotation','combined']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 arrays={};records={};boxes=[]
 for name in CASES:
  assert not (OUT/name/'input').exists()
  arrays[name]=[];records[name]=[]
  for i in range(31):
   p=OUT/name/'rendered'/f'{i:04d}.png';a=np.array(Image.open(p).convert('RGBA'));h,w=a.shape[:2]
   y,x=np.where(a[:,:,3]>127);cx=(x.min()+x.max())/2;cy=(y.min()+y.max())/2;dx,dy=np.rint([(w-1)/2-cx,(h-1)/2-cy]).astype(int)
   yy,xx=np.where(a[:,:,3]>0);assert min(yy+dy)>=0 and min(xx+dx)>=0 and max(yy+dy)<h and max(xx+dx)<w
   moved=np.zeros_like(a);moved[yy+dy,xx+dx]=a[yy,xx];assert np.array_equal(moved[yy+dy,xx+dx],a[yy,xx])
   y,x=np.where(moved[:,:,3]>0);boxes.append([x.min(),y.min(),x.max()+1,y.max()+1]);arrays[name].append(moved)
   records[name].append(dict(frame=i,seconds=i/6,translation_xy=[int(dx),int(dy)],silhouette_center_xy=[cx,cy],all_alpha_preserved=True,source_sha256=sha(p)))
 boxes=np.array(boxes);x0,y0=boxes[:,:2].min(0)-20;x1,y1=boxes[:,2:].max(0)+20;assert min(x0,y0)>=0 and x1<=w and y1<=h
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
 inputs={}
 for name in CASES:
  folder=OUT/name/'input';folder.mkdir()
  for i,a in enumerate(arrays[name]):Image.fromarray(a[y0:y1,x0:x1]).save(folder/f'{i:04d}.png')
  inputs[name]={p.name:sha(p) for p in sorted(folder.glob('*.png'))}
  for start in [0,16]:
   sheet=Image.new('RGB',(1440,1120),'#ced8e3');d=ImageDraw.Draw(sheet)
   for k,i in enumerate(range(start,min(31,start+16))):
    a=Image.open(folder/f'{i:04d}.png');panel=Image.new('RGBA',a.size,'#ced8e3');panel.alpha_composite(a);panel.thumbnail((350,245));x=k%4*360;y=k//4*280;sheet.paste(panel.convert('RGB'),(x+(360-panel.width)//2,y+30));d.text((x+8,y+4),f'{name} {i}: {i/6:.2f}s',font=font,fill='black')
   sheet.save(OUT/f'input-{name}-{start:02d}.jpg')
 assert len({inputs[n]['0000.png'] for n in CASES})==1
 prov=dict(frames_per_case=31,fps=6,records=records,input_hashes=inputs,shared_crop_xyxy=[int(x) for x in [x0,y0,x1,y1]],inverse='Original pixel = cropped pixel + common crop origin - translation_xy',no_alpha_loss=True,no_per_frame_scale=True)
 (OUT/'input-provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
 # Deliberately no geometry, rig, camera truth or joint/rotation schedule on GPU.
 protocol=json.loads((OUT/'protocol.json').read_text())
 gpu=dict(cases=CASES,frames=31,fps=6,seed=44,pipeline_sha256=protocol['pipeline_sha256'],input_hashes=inputs,shared_preprocessing=True)
 (OUT/'gpu-protocol.json').write_text(json.dumps(gpu,indent=2)+'\n')
 with tarfile.open(OUT/'input.tar.gz','w:gz') as archive:
  for name in CASES:archive.add(OUT/name/'input',arcname=name+'/input')
  archive.add(OUT/'gpu-protocol.json',arcname='protocol.json')
 print('93 inputs; identical opening; common crop',prov['shared_crop_xyxy'])

if __name__=='__main__':main()
