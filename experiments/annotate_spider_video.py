"""Sparse agent-observed feature positions for an explicit solver feasibility test."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parents[1]/'experiments/out/spider_walk_v2';O=P/'video-guided';a=np.load(O/'observations-lk.npz')
# Screen coordinates on reviewed 720x720 source images. Eight chains are
# negative-X front-to-back, then positive-X front-to-back; knee, ankle, tip.
points={
8:[[276,354],[273,373],[283,389],[270,315],[230,351],[223,385],[255,234],[211,250],[205,278],[289,165],[281,153],[275,145],[417,392],[422,442],[418,474],[468,336],[490,358],[496,375],[491,264],[534,285],[544,313],[494,201],[519,184],[526,193]],
13:[[288,368],[265,414],[272,448],[255,334],[235,360],[229,382],[248,251],[215,262],[210,286],[291,187],[272,196],[267,230],[430,398],[430,425],[424,442],[452,356],[482,397],[490,429],[505,302],[529,333],[534,366],[477,216],[514,218],[515,242]],
20:[[269,403],[267,421],[278,433],[260,376],[225,414],[217,452],[238,298],[205,322],[199,357],[281,219],[271,204],[272,195],[410,450],[417,495],[410,531],[462,391],[486,418],[488,432],[484,323],[526,355],[532,391],[491,255],[512,247],[510,272]],
25:[[278,438],[258,483],[263,517],[248,381],[229,405],[222,434],[245,297],[213,302],[206,323],[278,242],[261,264],None,[426,449],[428,470],[420,481],[446,421],[475,472],[480,503],[497,350],[522,379],[527,415],[472,273],[502,289],[498,324]],
30:[[264,452],[260,477],[270,496],[253,411],[221,444],[208,481],[239,337],[197,360],[188,396],[269,266],[258,257],[256,250],[405,476],[413,531],[405,566],[454,440],[475,475],[477,494],[492,366],[529,367],[537,374],[485,304],[504,301],[502,326]]}
frames=[0,8,13,20,25,30];w=Image.open(P/'source-frames/0000.png').width;xy=np.zeros((6,24,2));valid=np.ones((6,24));xy[0]=a['initial']
for i,f in enumerate(frames[1:],1):
 for j,p in enumerate(points[f]):
  if p is None:valid[i,j]=0
  else:xy[i,j]=np.array(p)*w/720
weights=np.tile([.8,.65,1.],(6,8));weights*=valid
# Folded far rear leg exposes a shorter projected chain; joint centers less clear.
for i,f in enumerate(frames):
 if f in [8,20,30]:weights[i,9:12]*=.5
np.savez_compressed(O/'observations-probe.npz',xy=xy,weights=weights,frames=frames,joints=a['joints'],names=a['names'],kinds=a['kinds'],A=a['A'],offset=a['offset'])
record=dict(reviewer='Codex agent',method='Agent-applied source-image landmark annotations at five difficult poses; frame0 from exact rendered-camera rig projection. This is an assisted feasibility experiment, not validated automatic tracking.',frames=frames,source_size=[w,w],coordinates_720=points,excluded=['Frame25 negative-X rear foot is occluded; zero fitting weight'],uncertainty=['Internal pivots approximated by visible joints; 5-15px ambiguity at720px review resolution.','Far rear folded joints downweighted.','Bone/leg identity inferred across the source sequence.'],tracking_control='Raw LK tracks preserved; several feet drift despite forward/back consistency, so not accepted as fitting observations.')
(O/'annotations.json').write_text(json.dumps(record,indent=2)+'\n')
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',12)
for i,f in enumerate(frames):
 im=Image.open(P/f'source-frames/{f:04d}.png').convert('RGB').resize((720,720));d=ImageDraw.Draw(im)
 for j,(x,y) in enumerate(xy[i]*720/w):
  if not weights[i,j]:continue
  color=(0,235,235) if j%3!=2 else (255,45,100);d.ellipse((x-3,y-3,x+3,y+3),fill=color);d.text((x+4,y),str(j),fill=color,font=font)
 im.save(O/f'annotated-{f:02d}.jpg')
