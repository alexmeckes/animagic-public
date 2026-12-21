"""Static coverage and cross-foot weight checks on the actual generated rig."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
P=R/'experiments/out/spider_walk';O=P/'skintokens';r=load_rig(O/'rig_data.npz');a=np.load(P/'original-mesh.npz');feet=np.load(P/'foot-regions.npz');dist,ix=cKDTree(a['vertices']).query(r.verts_world);assert dist.max()<1e-5
regions=feet['masks'][:,ix];rows=[];mass=regions.astype(float)@r.weights/regions.sum(1)[:,None]
for i,n in enumerate(feet['names']):
 j=int(mass[i].argmax());desc={j}
 for k,p in enumerate(r.parents):
  if p in desc:desc.add(k)
 influence=mass[:,sorted(desc)].sum(1);others=np.delete(influence,i)
 rows.append(dict(name=str(n),dominant_bone=r.bone_names[j],dominant_weight=float(mass[i,j]),own_subtree_weight=float(influence[i]),other_feet_max_subtree_weight=float(others.max()),head_world=r.arm_to_world(r.heads[j]).tolist()))
report=dict(bones=r.n_bones,vertices=len(r.verts_world),unweighted_vertices=int((r.weights.sum(1)<.99).sum()),surface_parity_max=float(dist.max()),feet=rows,unique_foot_drivers=len({x['dominant_bone'] for x in rows}),meaning='Static binding coverage only. Joint reach, deformation, motion, contacts and export are separate checks.')
(O/'rig-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',13)
for name,data in json.loads((O/'rig-projections.json').read_text()).items():
 im=Image.open(O/f'rig-{name}.png').convert('RGB');d=ImageDraw.Draw(im)
 for a,b in data['links']:d.line([tuple(data['points'][a]),tuple(data['points'][b])],fill='#19ffcf',width=4)
 for n,(x,y) in data['points'].items():d.ellipse((x-3,y-3,x+3,y+3),fill='#fff36c');d.text((x+5,y),n.replace('bone_',''),font=font,fill='#102530',stroke_width=1,stroke_fill='white')
 d.rectangle((0,0,900,40),fill='#14283b');d.text((14,10),f'Actual SkinTokens rig | {r.n_bones} bones | x-ray joint overlay',font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22),fill='white');im.save(O/f'rig-overlay-{name}.jpg',quality=95)
