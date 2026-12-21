"""Subframe and local-clearance audit of the saved, unmodified posture candidate."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_posture_fit import OUT,BASE,setup,vertices
from experiments.salvage_goofy_fall import dump,sha

def main():
 r,cam,m,base=setup();candidate=dict(np.load(OUT/'candidate.npz'));dom=r.weights.argmax(1);q=np.linspace(0,63,253);times=np.arange(64);meshes={};audit={}
 edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);edges,length=edges[length>1e-5],length[length>1e-5]
 for name,z in [('baseline',base),('candidate',candidate)]:
  local=z['R'].copy()
  for j,p in enumerate(r.parents):
   if p>=0:local[:,j]=z['R'][:,p].swapaxes(-1,-2)@z['R'][:,j]
  local=np.stack([Slerp(times,Rotation.from_matrix(local[:,j]))(q).as_matrix()for j in range(22)],1);G=[];P=[]
  for j,p in enumerate(r.parents):
   if p<0:G.append(local[:,j]);P.append(np.stack([np.interp(q,times,z['position'][:,0,k])for k in range(3)],-1))
   else:G.append(G[p]@local[:,j]);P.append(P[p]+np.einsum('tab,b->ta',G[p],r.heads[j]-r.heads[p]))
  dense=dict(R=np.stack(G,1),position=np.stack(P,1));V=vertices(r,dense);meshes[name]=V;ratio=np.linalg.norm(V[:,edges[:,0]]-V[:,edges[:,1]],axis=-1)/length
  stats=dict(samples=253,key_position_error=float(abs(dense['position'][::4]-z['position']).max()),full_mesh_edge_max=float(ratio.max()),full_mesh_edge_min=float(ratio.min()),feet={},arms={})
  for side,bones in [('L',[3,4]),('R',[7,8])]:
   h=V[:,np.isin(dom,bones),2].min(1)-r.verts_arm[:,2].min();stats['feet'][side]=dict(min_height=float(h.min()),samples_below_minus_005=int((h<-.005).sum()))
  # Same conservative side slab as prior arm clearance, recomputed on each body.
  # Negative margins can still lie in front/behind belly; not a collision detector.
  nonarm=~np.isin(dom,[12,13,14,15,18,19,20,21,16,17])
  for sign,side,u,e,h in [(1,'L',13,14,15),(-1,'R',19,20,21)]:
   reach=np.linalg.norm(r.heads[e]-r.heads[u])+np.linalg.norm(r.heads[h]-r.heads[e])+.09;distal=np.flatnonzero((dom==h)|((dom==e)&(abs(r.verts_arm[:,0])>abs(r.heads[e,0])+.04)));margins=[]
   for t in range(len(q)):
    mask=nonarm&(V[t,:,2]<dense['position'][t,u,2]-.03)&(V[t,:,2]>dense['position'][t,u,2]-reach)
    bound=(sign*V[t,mask,0]).max()+.003;margins.append(float((sign*V[t,distal,0]).min()-bound))
   stats['arms'][side]=dict(conservative_slab_margin_min=float(min(margins)),negative_samples=int((np.array(margins)<0).sum()))
  audit[name]=stats
 boots=np.isin(dom,[3,4,7,8]);audit['dense_boot_surface_max_difference']=float(abs(meshes['candidate'][:,boots]-meshes['baseline'][:,boots]).max());assert audit['dense_boot_surface_max_difference']==0
 assert audit['candidate']['key_position_error']<1e-6
 for path,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert sha(ROOT/path)==h,path
 dump(OUT/'subframe-audit.json',audit);print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
