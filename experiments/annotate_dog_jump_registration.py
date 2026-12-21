"""Initialize first-pose registration from reviewed target anatomy; save overlays."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_jump';path=OUT/'landmarks.json'
if not path.exists():
 target=json.loads((OUT/'target-landmarks.json').read_text());v=np.load(OUT/'output/deformations_vertices.npy')[0];x=np.load(OUT/'original-mesh.npz')['vertices'];c0=(x.min(0)+x.max(0))/2;c1=(v.min(0)+v.max(0))/2;ratio=np.ptp(v,axis=0)/np.ptp(x,axis=0)
 pts=[dict(**item,source=((np.array(item['target'])-c0)*ratio+c1).tolist(),provenance='Axis-aligned bounding-box initialization; must inspect/refine source overlays',confidence='unreviewed') for item in target['landmarks']]
 path.write_text(json.dumps(dict(status='needs_source_review',method='Reviewed original anatomy -> initial affine source mapping -> calibrated source overlay review; no animation frame edits',landmarks=pts,source_bbox=[v.min(0).tolist(),v.max(0).tolist()],initial_scale_xyz=ratio.tolist()),indent=2)+'\n')
data=json.loads(path.read_text());folder=OUT/'recovered-landmark-views';cams=json.loads((folder/'cameras.json').read_text());font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',15)
for name,c in cams.items():
 im=Image.open(folder/f'{name}.png').convert('RGB');d=ImageDraw.Draw(im)
 for i,p in enumerate(data['landmarks']):
  point=np.array(p['source'])-c['center'];u=450+np.dot(point,c['right'])*900/c['scale'];v=450-np.dot(point,c['up'])*900/c['scale'];color=(245,190,40) if p['source'][0]>=0 else (255,100,160);d.ellipse((u-4,v-4,u+4,v+4),fill=color);d.text((u+5,v-16),str(i),font=font,fill=color)
 im.save(folder/f'{name}-labels.jpg',quality=94)
