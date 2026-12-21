"""Frozen comparison and subframe support audit for local walking-contact candidate."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_contact_fit import OUT,BASE,CHAR
from experiments.salvage_goofy_fall import dump,sha
from animagic.rig import load_rig
from animagic.camera import PinholeCamera

def audit():
 r=load_rig(CHAR/'rig/rig_data.npz');dom=r.weights.argmax(1);f=json.loads((OUT/'fit.json').read_text());obs=json.loads((OUT/'observations-draft.json').read_text());stance=np.array(f['stance'],bool);core=np.array(f['stance_core'],bool);gate=np.array(f['belt_gate']);floor=r.verts_arm[:,2].min();coeff=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);camera=PinholeCamera.from_blender(json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high']);edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);edges,length=edges[length>1e-5],length[length>1e-5];meshes={};motions={};report={}
 for name in ['baseline','candidate']:
  z=np.load(OUT/(name+'.npz'));motions[name]=z;G,P=z['R'],z['position'];fps=float(z['fps']);v=np.einsum('tjab,njb->tna',G,coeff)+np.einsum('nj,tja->tna',r.weights,P);meshes[name]=v;stats={};projection=np.stack([camera.project(v[:,dom==j].mean(1))for j in [4,8]],1)
  strain=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/length
  for s,(side,a,t,bones) in enumerate([('L',3,4,[1,2,3,4]),('R',7,8,[5,6,7,8])]):
   ids=np.flatnonzero(np.isin(dom,[a,t]));foot=v[:,ids];height=foot[:,:,2].min(1)-floor;up=G[:,a,:,2];tilt=np.degrees(np.arccos(np.clip(up[:,2],-1,1)));patch=v[:,f['patch_ids'][s]].mean(1);vel=np.diff(patch,axis=0)*fps;expect=np.zeros_like(vel);expect[:,1]=f['belt_speed']*(gate[1:]+gate[:-1])/2;mask=core[1:,s]&core[:-1,s];beltres=np.linalg.norm(vel-expect,axis=-1);inside=np.isin(edges,ids).all(1);legedges=np.isin(dom[edges],bones).any(1)
   rows=[dict(frame=k,height=float(height[k]),sole_tilt_deg=float(tilt[k]),stance_assumed=bool(stance[k,s]))for k in range(len(P))];errs={}
   for split in ['fit','heldout']:
    selected=[o for o in obs if o['side']==s and o['split']==split];e=[float(np.linalg.norm(projection[o['frame'],s]-o['uv']))for o in selected];errs[split]=dict(count=len(e),mean=float(np.mean(e)),maximum=float(max(e)))
   stats[side]=dict(min_height=float(height.min()),max_height=float(height.max()),penetration_over_005_frames=int((height<-.005).sum()),stance_height_abs_mean=float(abs(height[stance[:,s]]).mean()),stance_height_abs_max=float(abs(height[stance[:,s]]).max()),stance_tilt_mean_deg=float(tilt[stance[:,s]].mean()),stance_tilt_max_deg=float(tilt[stance[:,s]].max()),swing_peak_clearance=float(height[~stance[:,s]].max()),belt_residual_mean=float(beltres[mask].mean()),belt_residual_max=float(beltres[mask].max()),boot_edge_stretch_max=float(strain[:,inside].max()),boot_edge_stretch_p99=float(np.percentile(strain[:,inside],99)),leg_edge_stretch_max=float(strain[:,legedges].max()),leg_edge_stretch_p99=float(np.percentile(strain[:,legedges],99)),source_toe_error_px=errs,frames=rows)
  report[name]=stats
 c=motions['candidate'];b=motions['baseline'];delta=np.array(f['upper_translation']);checks=dict(upper_global_rotation_max_error=float(abs(c['R'][:,9:]-b['R'][:,9:]).max()),upper_relative_joint_position_max_error=float(abs(c['position'][:,9:]-b['position'][:,9:]-delta[:,None]).max()),upper_translation_max=float(np.linalg.norm(delta,axis=-1).max()),bone_length_max_error=max(float(abs(np.linalg.norm(c['position'][:,j]-c['position'][:,r.parents[j]],axis=-1)-np.linalg.norm(r.heads[j]-r.heads[r.parents[j]])).max())for j in range(1,22)),rotation_orthogonality_max_error=float(abs(c['R']@c['R'].swapaxes(-1,-2)-np.eye(3)).max()))
 assert checks['upper_global_rotation_max_error']==0 and checks['upper_relative_joint_position_max_error']<1e-12 and checks['bone_length_max_error']<1e-10
 # Evaluate local-rotation SLERP plus root-linear sampling (four subdivisions).
 times=np.arange(len(c['R']));q=np.linspace(0,times[-1],4*(len(times)-1)+1);local=c['R'].copy()
 for j,parent in enumerate(r.parents):
  if parent>=0:local[:,j]=c['R'][:,parent].swapaxes(-1,-2)@c['R'][:,j]
 local=np.stack([Slerp(times,Rotation.from_matrix(local[:,j]))(q).as_matrix()for j in range(22)],1);G=[];P=[]
 for j,parent in enumerate(r.parents):
  if parent<0:G.append(local[:,j]);P.append(np.stack([np.interp(q,times,c['position'][:,0,k])for k in range(3)],-1))
  else:G.append(G[parent]@local[:,j]);P.append(P[parent]+np.einsum('tab,b->ta',G[parent],r.heads[j]-r.heads[parent]))
 G=np.stack(G,1);P=np.stack(P,1);sub={}
 for side,bs in [('L',[3,4]),('R',[7,8])]:
  ids=np.flatnonzero(np.isin(dom,bs));v=np.einsum('tjab,njb->tna',G,coeff[ids])+np.einsum('nj,tja->tna',r.weights[ids],P);h=v[:,:,2].min(1)-floor;sub[side]=dict(min_height=float(h.min()),below_minus_005_samples=int((h<-.005).sum()),samples=len(q))
 checks['subframe']=sub;checks['subframe_key_position_max_error']=float(abs(P[::4]-c['position']).max());assert checks['subframe_key_position_max_error']<1e-10
 assert all(sha(ROOT/p)==h for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items())
 dump(OUT/'metrics.json',report);dump(OUT/'validation.json',checks)
 print(json.dumps({n:{s:{k:v for k,v in st.items()if k!='frames'}for s,st in ss.items()}for n,ss in report.items()},indent=2));print(json.dumps(checks,indent=2))
if __name__=='__main__':audit()
