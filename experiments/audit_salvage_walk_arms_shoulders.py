"""Dense FK, protected-region and envelope validation for arms and shoulder trials."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_posture_fit import setup,vertices
from experiments.salvage_walk_reattach_arms import envelope,OUT as ARMS
from experiments.salvage_goofy_fall import dump
OUT=ROOT/'experiments/out/salvage_walk_shoulder_supports'

def main():
 r,cam,m,_=setup();previous=dict(np.load(ROOT/'experiments/out/salvage_walk_posture_fit/candidate.npz'));z=dict(np.load(ARMS/'candidate.npz'));old=r.weights.copy();new=np.load(OUT/'weights.npz')['weights'];dom=old.argmax(1);q=np.linspace(0,63,253);times=np.arange(64);meshes={};stats={};dd=np.load(ARMS/'clearance.npz');edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);lens=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);edges,lens=edges[lens>1e-5],lens[lens>1e-5]
 for name,motion,weights in [('previous',previous,old),('arms',z,old),('shoulder',z,new)]:
  L=motion['R'].copy()
  for j,p in enumerate(r.parents):
   if p>=0:L[:,j]=motion['R'][:,p].swapaxes(-1,-2)@motion['R'][:,j]
  L=np.stack([Slerp(times,Rotation.from_matrix(L[:,j]))(q).as_matrix()for j in range(22)],1);G=[];P=[]
  for j,p in enumerate(r.parents):
   if p<0:G.append(L[:,j]);P.append(np.stack([np.interp(q,times,motion['position'][:,0,k])for k in range(3)],-1))
   else:G.append(G[p]@L[:,j]);P.append(P[p]+np.einsum('tab,b->ta',G[p],r.heads[j]-r.heads[p]))
  G=np.stack(G,1);P=np.stack(P,1);r.weights=weights;V=vertices(r,dict(R=G,position=P));meshes[name]=V;ratio=np.linalg.norm(V[:,edges[:,0]]-V[:,edges[:,1]],axis=-1)/lens;st=dict(key_position_error=float(abs(P[::4]-motion['position']).max()),samples=253,edge_max=float(ratio.max()),edge_min=float(ratio.min()),boot_min_height={},clearance={});planes=envelope(r,V)
  for side,bs in [('L',[3,4]),('R',[7,8])]:st['boot_min_height'][side]=float(V[:,np.isin(dom,bs),2].min()-r.verts_arm[:,2].min())
  for side in ['near','far']:
   pts=V[:,dd[side+'_ids']];dist=(np.einsum('tva,tpa->tvp',pts,planes[:,:,:3])+planes[:,None,:,3]).max(-1);st['clearance'][side]=dict(worst_inside=float(np.maximum(-dist,0).max()),inside_vertex_samples=int((dist<0).sum()))
  stats[name]=st
 boots=np.isin(dom,[3,4,7,8]);head=dom==17;checks=dict(boot_surface_max_error=float(abs(meshes['shoulder'][:,boots]-meshes['previous'][:,boots]).max()),head_surface_max_error=float(abs(meshes['shoulder'][:,head]-meshes['previous'][:,head]).max()),skin_only_hand_surface_max_error=float(abs(meshes['shoulder'][:,np.isin(dom,[15,21])]-meshes['arms'][:,np.isin(dom,[15,21])]).max()))
 assert max(checks.values())<1e-10;assert max(s['key_position_error']for s in stats.values())<1e-6;dump(ARMS/'subframe-audit.json',dict(variants=stats,preservation=checks,interpolation='Local quaternion SLERP,linear root,FK; not engine playback. Envelope conservative convex body surface.'));print(json.dumps(dict(stats=stats,checks=checks),indent=2))
if __name__=='__main__':main()
