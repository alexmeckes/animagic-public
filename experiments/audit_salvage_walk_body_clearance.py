"""Prepare dense motion and verify protected surfaces before triangle audit."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_posture_fit import setup,vertices
from experiments.salvage_goofy_fall import dump
OUT=ROOT/'experiments/out/salvage_walk_full_body_clearance';BASE=ROOT/'experiments/out/salvage_walk_reattach_arms'
r,cam,m,_=setup();dom=r.weights.argmax(1);times=np.arange(64);q=np.linspace(0,63,253);cache={};mesh={};stats={}
for name,path in [('baseline',BASE/'candidate.npz'),('candidate',OUT/'candidate.npz')]:
 z=dict(np.load(path));L=z['R'].copy()
 for j,p in enumerate(r.parents):
  if p>=0:L[:,j]=z['R'][:,p].swapaxes(-1,-2)@z['R'][:,j]
 L=np.stack([Slerp(times,Rotation.from_matrix(L[:,j]))(q).as_matrix()for j in range(22)],1);G=[];P=[]
 for j,p in enumerate(r.parents):
  if p<0:G.append(L[:,j]);P.append(np.stack([np.interp(q,times,z['position'][:,0,k])for k in range(3)],-1))
  else:G.append(G[p]@L[:,j]);P.append(P[p]+np.einsum('tab,b->ta',G[p],r.heads[j]-r.heads[p]))
 G=np.stack(G,1);P=np.stack(P,1);cache[name+'_R']=G;cache[name+'_P']=P;V=vertices(r,dict(R=G,position=P));mesh[name]=V;stats[name]=dict(key_position_error=float(abs(P[::4]-z['position']).max()),boot_floor_min=[float(V[:,np.isin(dom,bs),2].min()-r.verts_arm[:,2].min())for bs in [[3,4],[7,8]]])
checks=dict(head_surface_error=float(abs(mesh['candidate'][:,dom==17]-mesh['baseline'][:,dom==17]).max()),boot_surface_error=float(abs(mesh['candidate'][:,np.isin(dom,[3,4,7,8])]-mesh['baseline'][:,np.isin(dom,[3,4,7,8])]).max()))
assert max(checks.values())==0;assert max(s['key_position_error']for s in stats.values())<1e-10
np.savez_compressed(OUT/'dense-motion.npz',times=q,**cache);dump(OUT/'subframe-preservation.json',dict(samples=253,stats=stats,checks=checks))
