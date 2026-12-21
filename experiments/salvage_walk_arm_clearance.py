"""Bounded walking-arm surface fit; hidden depth and twist are explicit priors."""
import json,sys
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.stages.ik import axis_angle_to_matrix
from experiments.salvage_landmark_fall import Model
from experiments.salvage_goofy_fall import sha,dump
OUT=ROOT/'experiments/out/salvage_walk_arm_clearance'
WALK=ROOT/'experiments/out/salvage_walk_first'
PRIOR=ROOT/'experiments/out/salvage_walk_head_stability'
CHAR=ROOT/'runs/salvage-conditioned-tumble'
ACTIVE=[13,14,15,19,20,21]

def run():
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'candidate.npz').exists(),'Preserve completed trial'
 paths=[Path(__file__),PRIOR/'stabilized.npz',WALK/'reference.mp4',WALK/'stages.json',CHAR/'rig/rig_data.npz',CHAR/'rig/rigged.glb',CHAR/'rig/turnaround/cameras.json']
 dump(OUT/'protocol.json',dict(hypothesis='First relaxed-arm trial intersects overalls; add conservative lateral body clearance to the same arm fit, preserving the failed trial.',path='video reconstruction, local post-inference arm recovery',services='Saved SkinTokens rig and MoCapAnything results; no new GPU, video or skin run.',observed='Largest blue component in manually checked native-image hand band y=330..549 is near L hand. Additional components area>1500 left of near hand are partial far R hand evidence; far identity inferred, duplicated video colors are not trusted rig labels.',prior='Global gravity-down arm reference, body-clearance-limited abduction and elbow flex; hand follows forearm without independent twist. Far swing softly opposes near swing. Valid only for this straight walk.',unknown='Hidden depth, palm twist, exact 3D motion, partial far-hand centroid bias. Source/camera correspondence remains assumed.',budget='One CPU float64 Adam fit, 400 steps lr=.025; 17 linearly interpolated temporal knots. No sweep.',holdout='Model frame%4==2 observations excluded from fit; same-video checks, not independent 3D truth.',preservation='Previous relaxed trial preserved at salvage_walk_arm_swing. Only six arm global rotations and four downstream joint heads change. Body/head/legs and skin weights fixed.',clearance='Frozen nonarm mesh lateral envelope below shoulder height and above maximum arm reach. Distal forearm/hand vertices constrained outside this conservative slab with 3mm margin. Envelope ignores forward-back clearance, so it can over-abduct an arm swinging in front of belly.',metrics='Per-side fit/heldout native-image centroid error, worst errors, arm lateral span, swing range, acceleration, per-arm mesh edge stretch, unchanged nonarm mesh, proper rotations and bone lengths.',hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}))
 rig=load_rig(CHAR/'rig/rig_data.npz');camera=PinholeCamera.from_blender(json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high']);m=Model(rig,camera)
 info=json.loads(Path(json.loads((WALK/'stages.json').read_text())['inputs']['conditioning']).read_text());indices=info['selected_indices'];cap=cv2.VideoCapture(str(WALK/'reference.mp4'));images=[];obs=[]
 while True:
  ok,bgr=cap.read()
  if not ok:break
  images.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
 cap.release()
 for t,f in enumerate(indices):
  hsv=cv2.cvtColor(images[f],cv2.COLOR_RGB2HSV);mask=((hsv[:,:,0]>=106)&(hsv[:,:,0]<=132)&(hsv[:,:,1]>=75)&(hsv[:,:,2]>=60)).astype('uint8');mask[:330]=0;mask[550:]=0
  n,labels,stats,centers=cv2.connectedComponentsWithStats(mask);ids=sorted([i for i in range(1,n) if stats[i,4]>1500],key=lambda i:stats[i,4],reverse=True)
  assert ids and stats[ids[0],4]>3500,(f,stats[ids,4]);near=ids[0]
  obs.append(dict(frame=t,source_frame=f,side=0,uv=centers[near].tolist(),area=int(stats[near,4]),split='heldout' if t%4==2 else 'fit'))
  for i in ids[1:]:
   if centers[i,0]<centers[near,0]-60:
    obs.append(dict(frame=t,source_frame=f,side=1,uv=centers[i].tolist(),area=int(stats[i,4]),split='heldout' if t%4==2 else 'fit'));break
 dump(OUT/'observations.json',obs)
 sheet=Image.new('RGB',(1280,720),'white')
 for k,t in enumerate([0,8,16,24,32,40,48,63]):
  im=Image.fromarray(images[indices[t]]);d=ImageDraw.Draw(im)
  for o in obs:
   if o['frame']==t:
    x,y=o['uv'];d.ellipse((x-12,y-12,x+12,y+12),outline='red',width=4);d.text((x+15,y),['L near','R far'][o['side']],fill='black',stroke_fill='white',stroke_width=2)
  sheet.paste(im.resize((320,360)),((k%4)*320,(k//4)*360))
 sheet.save(OUT/'observations.jpg')
 torch.set_num_threads(2);torch.set_default_dtype(torch.float64)
 z=np.load(PRIOR/'stabilized.npz');base={k:z[k].copy() for k in z.files};G0=torch.tensor(base['R']);P0=torch.tensor(base['position']);T=len(G0)
 coeff=m.coeff[:2];weights=m.weights[:2]
 dom=rig.weights.argmax(1);allcf=torch.tensor(rig.weights[:,:,None]*(rig.verts_arm[:,None,:]-rig.heads[None,:,:]));allwt=torch.tensor(rig.weights)
 frozen=m.skin(G0,P0,allcf,allwt).numpy();nonarm=~np.isin(dom,[12,13,14,15,18,19,20,21,16,17]);bound=[];distal=[]
 for s,(u,e,h) in enumerate([(13,14,15),(19,20,21)]):
  reach=np.linalg.norm(rig.heads[e]-rig.heads[u])+np.linalg.norm(rig.heads[h]-rig.heads[e])+.09
  side=1 if s==0 else -1;b=[]
  for t in range(T):
   mask=nonarm&(frozen[t,:,2]<base['position'][t,u,2]-.03)&(frozen[t,:,2]>base['position'][t,u,2]-reach)
   b.append(float((side*frozen[t,mask,0]).max())+.003)
  bound.append(torch.tensor(b));distal.append(np.flatnonzero((dom==h)|((dom==e)&(abs(rig.verts_arm[:,0])>abs(rig.heads[e,0])+.04)))[::3])
 dump(OUT/'clearance-envelope.json',dict(lateral_outside_bound=[b.tolist() for b in bound],vertex_ids=[x.tolist() for x in distal],margin=.003))
 knots=torch.nn.Parameter(torch.zeros(17,2,3));opt=torch.optim.Adam([knots],lr=.025)
 def motion():
  v=torch.nn.functional.interpolate(knots.permute(1,2,0).reshape(1,6,17),size=T,mode='linear',align_corners=True).reshape(2,3,T).permute(2,0,1)
  swing=.95*torch.tanh(v[:,:,0]);abd=.45+.42*torch.tanh(v[:,:,1]);flex=.26+.26*torch.tanh(v[:,:,2]);G=list(G0.unbind(1));P=list(P0.unbind(1));zero=torch.zeros(T)
  for s,(u,e,h) in enumerate([(13,14,15),(19,20,21)]):
   sign=1 if s==0 else -1
   down=axis_angle_to_matrix(torch.stack([zero,sign*(np.pi/2-abd[:,s]),zero],-1))
   upper=axis_angle_to_matrix(torch.stack([swing[:,s],zero,zero],-1))@down
   fore=axis_angle_to_matrix(torch.stack([swing[:,s]-flex[:,s],zero,zero],-1))@down
   G[u]=upper;G[e]=fore;G[h]=fore
   P[e]=P[u]+(upper@(m.heads[e]-m.heads[u])[:,None])[...,0]
   P[h]=P[e]+(fore@(m.heads[h]-m.heads[e])[:,None])[...,0]
  G=torch.stack(G,1);P=torch.stack(P,1);uv=m.project(m.skin(G,P,coeff,weights))
  return G,P,uv,swing,abd,flex
 fit=[o for o in obs if o['split']=='fit'];ti=torch.tensor([o['frame'] for o in fit]);si=torch.tensor([o['side'] for o in fit]);targets=torch.tensor([o['uv'] for o in fit]);confidence=torch.tensor([1. if o['side']==0 else .35 for o in fit])
 for step in range(400):
  opt.zero_grad();G,P,uv,swing,abd,flex=motion()
  loss=(((uv[ti,si]-targets)/20).square().mean(-1)*confidence).mean()+.1*(swing.sum(1)).square().mean()+.15*((abd-.17)/.14).square().mean()+.03*((flex-.26)/.26).square().mean()+2*(knots[2:]-2*knots[1:-1]+knots[:-2]).square().mean()
  for s in [0,1]:
   points=m.skin(G,P,allcf[distal[s]],allwt[distal[s]]);outside=(1 if s==0 else -1)*points[:,:,0]
   loss=loss+20*(torch.relu(bound[s][:,None]-outside)/.03).square().mean()
  loss.backward();opt.step()
 with torch.no_grad():G,P,uv,swing,abd,flex=motion()
 candidate={k:v.copy() for k,v in base.items()};candidate['R']=G.numpy();candidate['position']=P.numpy();np.savez_compressed(OUT/'baseline.npz',**base);np.savez_compressed(OUT/'candidate.npz',**candidate)
 dump(OUT/'parameters.json',dict(swing_deg=np.degrees(swing.numpy()).tolist(),abduction_deg=np.degrees(abd.numpy()).tolist(),elbow_flex_deg=np.degrees(flex.numpy()).tolist(),knots=knots.detach().numpy().tolist(),loss=float(loss.detach())))
 dom=rig.weights.argmax(1);cf=torch.tensor(rig.weights[:,:,None]*(rig.verts_arm[:,None,:]-rig.heads[None,:,:]));wt=torch.tensor(rig.weights);edges=np.unique(np.sort(np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]]),axis=1),axis=0);rest=np.linalg.norm(rig.verts_arm[edges[:,0]]-rig.verts_arm[edges[:,1]],axis=-1);edges,rest=edges[rest>1e-5],rest[rest>1e-5]
 report={};meshes={}
 for name,q in [('baseline',base),('candidate',candidate)]:
  g=torch.tensor(q['R']);p=torch.tensor(q['position']);projection=m.project(m.skin(g,p,coeff,weights)).numpy();mesh=m.skin(g,p,cf,wt).numpy();meshes[name]=mesh;rows=[]
  for o in obs:rows.append(dict(**o,error_px=float(np.linalg.norm(projection[o['frame'],o['side']]-o['uv']))))
  stats={}
  for s in [0,1]:
   for split in ['fit','heldout']:
    errors=[o['error_px'] for o in rows if o['side']==s and o['split']==split];stats[f'{s}_{split}']=dict(n=len(errors),mean=float(np.mean(errors)),max=float(max(errors))) if errors else dict(n=0)
  strain=np.linalg.norm(mesh[:,edges[:,0]]-mesh[:,edges[:,1]],axis=-1)/rest;arms={}
  for s,bones in [('L',[13,14,15]),('R',[19,20,21])]:
   region=np.isin(dom[edges],bones).any(1);arms[s]=dict(edge_stretch_max=float(strain[:,region].max()),edge_stretch_p99=float(np.percentile(strain[:,region],99)),vertex_accel_max=float(np.linalg.norm(np.diff(mesh[:,np.isin(dom,bones)],n=2,axis=0)*float(q['fps'])**2,axis=-1).max()))
  report[name]=dict(errors=stats,arms=arms,frames=rows,wrist_lateral_offset_mean=float(abs(q['position'][:,[15,21],0]-q['position'][:,[13,19],0]).mean()))
 unaffected=rig.weights[:,ACTIVE].sum(1)==0;other=[j for j in range(22) if j not in ACTIVE];fixedpos=[j for j in range(22) if j not in [14,15,20,21]]
 checks=dict(other_rotations_max_error=float(abs(candidate['R'][:,other]-base['R'][:,other]).max()),fixed_positions_max_error=float(abs(candidate['position'][:,fixedpos]-base['position'][:,fixedpos]).max()),unaffected_mesh_max_error=float(abs(meshes['candidate'][:,unaffected]-meshes['baseline'][:,unaffected]).max()),orthogonality_max_error=float(abs(G.numpy()@G.numpy().swapaxes(-1,-2)-np.eye(3)).max()),determinant_min=float(np.linalg.det(G.numpy()).min()),arm_bone_length_max_error=max(float(abs(np.linalg.norm(candidate['position'][:,j]-candidate['position'][:,rig.parents[j]],axis=-1)-np.linalg.norm(rig.heads[j]-rig.heads[rig.parents[j]])).max()) for j in [14,15,20,21]))
 assert checks['other_rotations_max_error']==checks['fixed_positions_max_error']==checks['unaffected_mesh_max_error']==0
 assert checks['orthogonality_max_error']<1e-6 and checks['arm_bone_length_max_error']<1e-10
 dump(OUT/'preservation.json',checks);dump(OUT/'metrics.json',report);print(json.dumps({k:{a:b for a,b in v.items() if a!='frames'} for k,v in report.items()},indent=2))
if __name__=='__main__':run()
