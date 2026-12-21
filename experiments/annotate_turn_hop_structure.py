"""Agent-reviewed sparse evidence; no inferred point masquerades as observation."""
from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_structure'
# Coordinates below are in the reviewed source image scaled to 360px width.
# Image size is 1156x917, never512x512. The original frame is retained unchanged.
names=['pelvis','chest','head','nose','front_left','front_right','hind_left','hind_right','tail_tip']
source={
 0:[[284,145],[140,153],[95,48],[25,69],[134,253],[115,251],[293,254],[276,246],[334,32]],
 15:[[234,148],[108,147],[89,83],[70,92],[63,247],[41,242],[235,243],[217,240],[347,129]],
 16:[[248,159],[170,149],[153,65],[150,67],[134,218],[76,216],[263,262],[227,267],[299,192]],
 17:[[125,151],[184,158],[194,87],[228,84],[216,238],[164,233],None,[104,236],None],
 18:[[66,146],[220,162],[253,112],[293,105],[255,247],[220,252],[103,243],[62,245],[51,31]],
 19:[[102,163],[228,177],[287,126],[320,120],[292,224],[252,227],[125,215],[80,214],[38,153]]}
# Sparse center estimates in independent-shape coordinates, reviewed in exact
# orthographic side/front/top views. Internal joints are inferred centers.
# Detached front-paw fragments at17 are explicitly excluded, as is its far hind paw.
spatial={
 15:[[.01,.38,-.08],[0,-.35,-.04],[-.045,-.585,.41],None,[.15,-.78,-.61],[-.15,-.78,-.61],[.16,.25,-.65],[-.14,.25,-.65],[0,.92,.04]],
 16:[[-.066,.192,-.15],[-.186,-.24,.0],[-.27,-.375,.46],None,[.06,-.70,-.40],[-.43,-.54,-.40],[-.03,.225,-.75],[-.36,.15,-.696],[.12,.73,-.54]],
 17:[[.51,-.24,-.105],[-.225,-.21,-.06],[-.42,-.234,.36],None,None,None,[.405,-.435,-.65],None,[.93,.16,-.02]],
 18:[[.18,-.495,-.006],[-.30,.024,-.135],[-.375,.15,.30],None,[-.42,-.06,-.63],[-.18,.34,-.63],[.18,-.75,-.63],[.375,-.495,-.63],[.44,-.84,.55]],
 19:[[.324,-.384,-.09],[-.174,-.009,-.24],[-.378,.111,.24],None,[-.45,.21,-.525],[-.15,.77,-.525],[.264,-.585,-.516],[.48,-.336,-.49],[.84,-.88,-.22]]}
rows=[]
for f in range(15,20):
 torso=np.array(spatial[f][1])-np.array(spatial[f][0]);yaw=float(np.arctan2(torso[0],-torso[1]))
 rows.append(dict(frame=f,shape_body_yaw=yaw,landmarks=[dict(name=n,source_xy=None if xy is None else (np.array(xy)*1156/360).tolist(),source_weight=0 if xy is None else (.35 if j<3 else (0.35 if j==8 else 1.)),source_evidence='unknown/occluded' if xy is None else ('inferred internal center' if j<3 else 'agent-picked visible source feature; side identity inferred from ordered sequence'),shape_xyz=xyz,shape_weight=0 if xyz is None else (.4 if j<3 else .25),shape_evidence='unknown or broken/disconnected geometry; excluded' if xyz is None else 'agent-estimated landmark in predicted 3D surface, not ground truth') for j,(n,xy,xyz) in enumerate(zip(names,source[f],spatial[f]))]))
a=dict(reviewer='Codex agent',user_acceptance=None,method='Manual agent-applied sparse annotations from source images and three calibrated spatial-shape views. No automatic landmark detection claim.',names=names,calibration=dict(frame=0,source_xy={n:(np.array(source[0][j])*1156/360).tolist() for j,n in enumerate(names) if j>=3},method='One orthographic camera fitted to visible nose, four paws and tail tip of original rest model in source frame0; fixed thereafter.'),frames=rows,source_size=[1156,917],body_frame='Remove shape pelvis translation and torso yaw before using spatial landmarks as weak body-relative pose evidence. Root orientation comes from source2D. This does not assert ActionMesh world yaw is calibrated.',ambiguities=['Anatomical left/right is inferred across the ordered source; not independently verified.', 'Frame17 source hind_left is occluded; shape front paws and hind_right are excluded.', 'Source chest/pelvis/head internal centers are approximate, low-weight priors.', 'Shape markers are approximate inferred centers; skin landmarks and joint pivots can differ.'])
assert not (P/'annotations.json').exists();(P/'annotations.json').write_text(json.dumps(a,indent=2)+'\n')
# Fix the early contact-sheet label before that file becomes review evidence.
from PIL import Image,ImageDraw,ImageFont
im=Image.new('RGB',(1800,350),'#e7edf4');d=ImageDraw.Draw(im)
for j,f in enumerate(range(15,20)):
 x=Image.open(P/f'source_frames/{f:04d}.png').convert('RGBA');x.thumbnail((360,300));im.paste(x,(j*360,45),x);d.text((j*360+8,8),f'Frame {f}; source 1156x917',fill='black')
im.save(P/'source-review.jpg')
