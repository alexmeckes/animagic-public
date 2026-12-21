"""Bounded anatomical pose fit to source landmarks and body-relative shape evidence."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,torch
from scipy.optimize import least_squares
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
P=R/'experiments/out/dog_turn_hop_structure'
ORIENTATION='--orientation' in sys.argv
BASE=P
if ORIENTATION:P=P/'orientation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(P/n).write_text(json.dumps(x,indent=2)+'\n')
def euler_np(q):
 a,b,c=q;rx=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]]);ry=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]]);rz=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]])
 return rz@ry@rx

def main():
 assert not (P/'motion.npz').exists(),'Preserve existing fit'
 start=time.time();torch.set_num_threads(4);dtype=torch.float64
 tensor=lambda x:torch.tensor(x,dtype=dtype)
 r=load_rig(P/'rig_data.npz');rest=np.load(P/'rest.npz');v=rest['vertices'];heads=rest['heads'];parents=r.parents;B=len(parents);F=5;H=float(np.ptp(v[:,2]));ann=json.loads((P/'annotations.json').read_text());names=ann['names']
 # Skin-driven point measurements: means of selected real vertices. Body centers
 # use actual joints. No animated dense mesh supplies fitting targets.
 marker_masks={}
 original=r.verts_world
 for side,sgn in [('left',1),('right',-1)]:
  for part,ytest in [('front',original[:,1]<-.08),('hind',original[:,1]>.15)]:marker_masks[f'{part}_{side}']=(original[:,0]*sgn>.025)&ytest&(original[:,2]<.055)
 for n,point in [('nose',[0,-.411,.465]),('tail_tip',[0,.410,.60])]:
  ids=np.argsort(np.linalg.norm(original-np.array(point),axis=1))[:16];mask=np.zeros(len(v),bool);mask[ids]=True;marker_masks[n]=mask
 np.savez_compressed(P/'marker-regions.npz',**marker_masks)
 W=np.zeros((len(names),B));C=np.zeros((len(names),B,3));joint_markers={0:0,1:2,2:8}
 for m,n in enumerate(names):
  if m in joint_markers:W[m,joint_markers[m]]=1
  else:
   use=marker_masks[n];assert use.sum()>0;W[m]=r.weights[use].mean(0);C[m]=(r.weights[use,:,None]*(v[use,None,:]-heads[None])).mean(0)
 rest_markers=np.einsum('mb,bj->mj',W,heads)+C.sum(1)
 def camera(params):
  az,el,logscale,tx,ty=params;right=np.array([-np.sin(az),np.cos(az),0]);up=np.array([-np.sin(el)*np.cos(az),-np.sin(el)*np.sin(az),np.cos(el)])
  return np.stack([right,-up]),np.exp(logscale),np.array([tx,ty])
 use=[names.index(n) for n in ann['calibration']['source_xy']];obs=np.array(list(ann['calibration']['source_xy'].values()))
 def residual(z):
  mat,sc,shift=camera(z);return (rest_markers[use]@mat.T*sc+shift-obs).ravel()
 cal=least_squares(residual,[0,.12,np.log(550),578,458],bounds=([-.7,-.1,np.log(100),-500,-500],[.7,.5,np.log(1500),1700,1500]),max_nfev=150)
 cam,sc,shift=camera(cal.x);cerr=np.linalg.norm(residual(cal.x).reshape(-1,2),axis=1)
 save('camera.json',dict(azimuth=float(cal.x[0]),elevation=float(cal.x[1]),matrix=cam.tolist(),scale=float(sc),shift=shift.tolist(),rms_pixels=float(np.sqrt(np.mean(cerr**2))),max_pixels=float(cerr.max()),calibration_names=[names[i] for i in use],errors_pixels=cerr.tolist(),method='Single weak-perspective camera, fit on frame0 source landmarks only. Does not establish a calibrated physical AI camera.',success=bool(cal.success)))
 assert cal.success and np.max(cerr)<70,'Opening calibration failed; inspect before pose fit'
 lower=np.zeros((B,3));upper=np.zeros((B,3))
 def bound(ids,lo,hi):lower[ids]=np.deg2rad(lo);upper[ids]=np.deg2rad(hi)
 bound([0],[-30,-30,-180],[30,30,180]);bound([1,2],[-25,-15,-20],[25,15,20]);bound([7],[-45,-25,-35],[45,25,35]);bound([8],[-35,-35,-45],[35,35,45])
 bound([3,13,21,26],[-110,-25,-25],[75,25,25]);bound([4,14,22,27],[-10,-10,-10],[140,10,10]);bound([5,15],[-55,-15,-15],[55,15,15]);bound([23,28],[-115,-15,-15],[40,15,15]);bound([24,29],[-50,-10,-10],[50,10,10]);bound([17,18,19],[-75,-35,-35],[75,35,35])
 # Ears and terminal toe rotations stay at rest relative to their parent.
 active=np.flatnonzero((upper-lower).ravel()>0);lo=tensor(lower.ravel()[active]);hi=tensor(upper.ravel()[active]);mid=(lo+hi)/2;half=(hi-lo)/2
 params0=np.arctanh(np.clip(-mid.numpy()/half.numpy(),-.999999,.999999));u=torch.nn.Parameter(tensor(np.tile(params0,(F,1))))
 root=torch.nn.Parameter(tensor(np.zeros((F,3))))
 shape=np.zeros((F,len(names),3));shape_weight=np.zeros((F,len(names)));observed=np.zeros((F,len(names),2));obs_weight=np.zeros((F,len(names)))
 for i,row in enumerate(ann['frames']):
  center=np.array(row['landmarks'][0]['shape_xyz']);rot=euler_np([0,0,row['shape_body_yaw']])
  for j,x in enumerate(row['landmarks']):
   if x['shape_xyz'] is not None:shape[i,j]=(np.array(x['shape_xyz'])-center)@rot;shape_weight[i,j]=x['shape_weight']
   if x['source_xy'] is not None:observed[i,j]=x['source_xy'];obs_weight[i,j]=x['source_weight']
  dx=observed[i,1,0]-observed[i,0,0];length=np.linalg.norm(heads[2]-heads[0]);yaw=np.arccos(np.clip(-dx/(length*sc),-.98,.98))+cal.x[0]
  idx=list(active).index(2);u.data[i,idx]=np.arctanh(np.clip(yaw/np.pi,-.95,.95))
 obs=tensor(observed);ow=tensor(obs_weight);sp=tensor(shape);sw=tensor(shape_weight);ct=tensor(cam);offset=tensor(shift);hd=tensor(heads);wt=tensor(W);cf=tensor(C)
 def fk():
  values=mid+half*torch.tanh(u);flat=torch.zeros((F,B*3),dtype=dtype);flat[:,active]=values;q=flat.reshape(F,B,3);a,b,c=q.unbind(-1);cx,sx=a.cos(),a.sin();cy,sy=b.cos(),b.sin();cz,sz=c.cos(),c.sin();zero=torch.zeros_like(a);one=torch.ones_like(a)
  rx=torch.stack([one,zero,zero,zero,cx,-sx,zero,sx,cx],-1).reshape(F,B,3,3);ry=torch.stack([cy,zero,sy,zero,one,zero,-sy,zero,cy],-1).reshape(F,B,3,3);rz=torch.stack([cz,-sz,zero,sz,cz,zero,zero,zero,one],-1).reshape(F,B,3,3);local=rz@ry@rx;rot=[];pos=[]
  for j,p in enumerate(parents):
   if p<0:rot.append(local[:,j]);pos.append(hd[j]+root)
   else:rot.append(rot[p]@local[:,j]);pos.append(pos[p]+torch.einsum('fij,j->fi',rot[p],hd[j]-hd[p]))
  rot=torch.stack(rot,1);pos=torch.stack(pos,1);markers=torch.einsum('fbij,mbj->fmi',rot,cf)+torch.einsum('mb,fbi->fmi',wt,pos)
  return q,rot,pos,markers
 # Set root translation from pelvis projection; use minimum-norm displacement
 # in the camera plane. Camera-depth translation remains at its initial zero.
 with torch.no_grad():
  _,_,pos,_=fk();desired=(obs[:,0]-offset)/sc;delta=desired-pos[:,0]@ct.T;root.copy_(delta@ct)
 if ORIENTATION:
  previous=np.load(BASE/'motion.npz');angles=previous['angles'].reshape(F,-1)[:,active]
  u.data.copy_(tensor(np.arctanh(np.clip((angles-mid.numpy())/half.numpy(),-.999999,.999999))))
  root.data.copy_(tensor(previous['root']*json.loads((P/'registration.json').read_text())['scale']))
  orientation=json.loads((P/'orientation-evidence.json').read_text())
  toe_dir=tensor(orientation['toe_image_directions']);toe_valid=tensor(orientation['toe_valid'])
 settings=dict(frames=list(range(15,20)),joint_bounds_degrees=dict(lower=np.rad2deg(lower).tolist(),upper=np.rad2deg(upper).tolist()),fixed_rotations=[r.bone_names[j] for j in range(B) if np.all(upper[j]==lower[j])],body_iterations=120,joint_iterations=320,loss_weights=dict(source2d=1.,body_relative_shape=.08,rotation_prior=.00004,adjacent_rotation=.00002,depth_prior=.00001),normalized_source_height=float(sc*H),initialization='Source chest/pelvis projected separation, front-facing hemisphere from source review. Shape global yaw removed; no per-frame camera.',frozen=dict(annotations=sha(P/'annotations.json'),rig=sha(P/'rig_data.npz'),rest=sha(P/'rest.npz'),script=sha(Path(__file__))),source_landmarks='Agent annotated; not a fully automatic detection benchmark',no_dense_displacement_targets=True)
 save('fit-protocol.json',settings)
 if ORIENTATION:
  settings['body_iterations']=0;settings['initialization']='Frozen first skeletal fit; one320-iteration orientation correction'
  settings['loss_weights'].update(head_facing=.01,toe_direction=.001,landing_sole=.001)
  settings['frozen']['previous_motion']=sha(BASE/'motion.npz');settings['frozen']['orientation_evidence']=sha(P/'orientation-evidence.json');save('fit-protocol.json',settings)
 bodymask=torch.zeros_like(u);bodymask[:,[list(active).index(j) for j in [0,1,2]]]=1
 # Body pass changes root only, using torso/head source centers (not paws).
 history=[]
 for stage,budget in ([('joints',320)] if ORIENTATION else [('body',120),('joints',320)]):
  opt=torch.optim.LBFGS([u,root],max_iter=budget,max_eval=int(budget*1.3),lr=.8,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-11,history_size=30)
  def closure():
   opt.zero_grad();q,rot,pos,marks=fk();uv=marks@ct.T*sc+offset;weights=ow.clone()
   if stage=='body':weights[:,3:]=0
   l2d=((uv-obs)/(sc*H)).square().sum(-1);l2d=(l2d*weights).sum()/weights.sum()
   # Shape evidence is body-relative: global heading is estimated from video.
   yaw=q[:,0,2];co,si=yaw.cos(),yaw.sin();z=torch.zeros_like(co);one=torch.ones_like(co);rz=torch.stack([co,-si,z,si,co,z,z,z,one],-1).reshape(F,3,3)
   canonical=torch.einsum('fmi,fij->fmj',marks-pos[:,:1],rz)
   l3d=(((canonical-sp)/H).square().sum(-1)*sw).sum()/sw.sum()
   prior=q[:,1:].square().mean();smooth=(q[1:]-q[:-1]).square().mean();back=torch.linalg.cross(ct[0],-ct[1]);depth=(root@back).square().mean()/H**2
   loss=l2d+(.08*l3d if stage=='joints' else 0)+.00004*prior+.00002*smooth+.00001*depth
   if ORIENTATION:
    facing=torch.einsum('fij,j->fi',rot[:,8],tensor([0,-1,0]))@back
    head_facing=torch.relu(.1-facing).square().mean()
    feet=rot[:,[15,5,24,29]];forward=-feet[:,:,:,1];projected=forward@ct.T
    projected=projected/torch.sqrt(projected.square().sum(-1,keepdim=True)+.0025)
    toe=((projected-toe_dir).square().sum(-1)*toe_valid).sum()/toe_valid.sum()
    sole=(feet[[0,3,4],:,:,2]-tensor([0,0,1])).square().sum(-1).mean()
    loss=loss+.01*head_facing+.001*toe+.001*sole
   loss.backward()
   if stage=='body':u.grad*=bodymask
   history.append(dict(stage=stage,total=float(loss.detach()),source=float(l2d.detach()),shape=float(l3d.detach())))
   if len(history)%30==0:print(stage,len(history),history[-1],flush=True)
   return loss
  opt.step(closure)
 with torch.no_grad():q,rot,pos,marks=[x.numpy() for x in fk()]
 verts=np.zeros((F,len(v),3))
 for j in range(B):verts+=r.weights[None,:,j,None]*(np.einsum('fij,vj->fvi',rot[:,j],v-heads[j])+pos[:,j,None,:])
 # Save in original rig coordinates for actual Blender armature evaluation.
 registration=json.loads((P/'registration.json').read_text());scale=registration['scale'];translation=np.array(registration['offset'])
 np.savez_compressed(P/'motion.npz',R=rot,position=(pos-translation)/scale,angles=q,root=root.detach().numpy()/scale,fps=6,frame_indices=np.arange(15,20))
 np.savez_compressed(P/'evaluated.npz',vertices=(verts-translation)/scale,vertices_recovery=verts,joints_recovery=pos,markers=marks,faces=r.faces,frame_indices=np.arange(15,20))
 uv=marks@cam.T*sc+shift;errors=np.linalg.norm(uv-observed,axis=-1)
 length0=np.linalg.norm(heads[1:]-heads[parents[1:]],axis=1);lengths=np.linalg.norm(pos[:,1:]-pos[:,parents[1:]],axis=-1)
 assert np.isfinite(verts).all() and np.max(abs(lengths-length0))<1e-8
 assert np.all(q>=lower-1e-8) and np.all(q<=upper+1e-8)
 metrics=dict(status='completed_needs_visual_review',elapsed_seconds=time.time()-start,source_reprojection_pixels=[{names[j]:float(errors[i,j]) if obs_weight[i,j]>0 else None for j in range(len(names))} for i in range(F)],source_visible_p95_pixels=float(np.percentile(errors[obs_weight>0],95)),bone_length_max_error=float(np.max(abs(lengths-length0))),yaw_degrees=np.rad2deg(q[:,0,2]).tolist(),joint_bounds_pass=True,history=history,unknown_source=int((obs_weight==0).sum()),unknown_shape=int((shape_weight==0).sum()),limits='Sparse source observations and inferred shape landmarks are fit targets, not held-out ground truth. No full sequence/contact/export/engine acceptance.')
 save('fit-metrics.json',metrics);save('projected-markers.json',dict(names=names,points=uv.tolist(),source=observed.tolist(),weights=obs_weight.tolist(),frames=list(range(15,20))));print('DONE',metrics['source_visible_p95_pixels'],metrics['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
