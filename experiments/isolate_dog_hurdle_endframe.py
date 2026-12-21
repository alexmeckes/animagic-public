"""Exclude the deliberately blue static hurdle from BRIA foreground, without recentering."""
from pathlib import Path
import json,hashlib,tarfile,shutil
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_endframe'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 raw=OUT/'input-bria';assert not raw.exists(),'Preserve completed isolation'
 (OUT/'input').rename(raw);(OUT/'input').mkdir()
 shutil.copyfile(OUT/'input-provenance.json',OUT/'input-provenance-bria.json');shutil.copyfile(OUT/'input.tar.gz',OUT/'input-bria.tar.gz')
 records=[]
 for p in sorted(raw.glob('*.png')):
  a=np.array(Image.open(p).convert('RGBA'));rgb=a[:,:,:3].astype(float);blue=(rgb[:,:,2]>1.25*rgb[:,:,0])&(rgb[:,:,2]>1.15*rgb[:,:,1])&(rgb[:,:,2]>50)
  # Slight dilation removes the antialiased blue silhouette; no connected-component deletion.
  exclusion=cv2.dilate(blue.astype('uint8'),np.ones((3,3),np.uint8))>0
  removed=int(((a[:,:,3]>127)&exclusion).sum());a[:,:,3][exclusion]=0
  Image.fromarray(a).save(OUT/'input'/p.name)
  records.append(dict(frame=int(p.stem),removed_foreground_pixels=removed,remaining_foreground_pixels=int((a[:,:,3]>127).sum())))
 provenance=json.loads((OUT/'input-provenance.json').read_text());provenance.update(obstacle_exclusion=dict(rule='B>1.25R and B>1.15G and B>50, dilated by3x3; colors byte RGB',reason='Deliberately blue static hurdle is not part of animated character',records=records,limits='Color rule may remove blue-lit pixels; all selected masks require visual review'),input_hashes={p.name:sha(p) for p in sorted((OUT/'input').glob('*.png'))})
 (OUT/'input-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 with tarfile.open(OUT/'input.tar.gz','w:gz') as archive:archive.add(OUT/'input',arcname='input')
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
 for chunk in range(3):
  ids=list(range(chunk*11,min(31,(chunk+1)*11)));sheet=Image.new('RGB',(1500,360*((len(ids)+2)//3)),(225,232,241))
  for j,i in enumerate(ids):
   rgba=Image.open(OUT/'input'/f'{i:04d}.png');bg=Image.new('RGBA',rgba.size,(205,215,228,255));im=Image.alpha_composite(bg,rgba).convert('RGB');im.thumbnail((500,320));sheet.paste(im,(j%3*500+(500-im.width)//2,j//3*360+30));ImageDraw.Draw(sheet).text((j%3*500+5,j//3*360),f'{i} | {i/6:.3f}s | dog only',font=font,fill='black')
  sheet.save(OUT/f'isolated-input-{chunk}.jpg',quality=94)
 print('ISOLATED31',flush=True)
if __name__=='__main__':main()
