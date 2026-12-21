"""Correct wrist/forearm orientation on frozen authored fall joint positions."""
from pathlib import Path
import sys,json
import numpy as np,torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from salvage_hand_followthrough import old,ease,align,mix
BASE=ROOT/'experiments/out/salvage_collapse_fall/default.npz'
OUT=ROOT/'experiments/out/salvage_wrist_alignment'
def main():
 OUT.mkdir(exist_ok=False)
 old.save(OUT/'protocol.json',dict(date='2026-09-13',user_rejection='Hands bend and look completely unnatural; prior follow-through candidate explicitly rejected.',hypothesis='Independent world-flat hand rotations cause large wrist bends; align forearm roll with palm preparation and bound relative wrist rotation.',path='Local orientation repair of authored seed; no learned inference, finger rig, skin edit or video fit.',budget='One fixed18degree wrist-limit candidate, no sweep.',fixed='All joint positions and rotations outside forearms/hands. Root, torso, legs and motion timing unchanged from authored seed; previous flex/stagger not reused.',change='From20..45 smoothly align forearm roll to hand orientation without moving joint heads; bound hand rotation relative to corrected forearm to18degrees after45.',limits='18degree limit is an authored conservative trial prior, not an anatomical universal. Palm support may change and must be checked on actual skin. No finger articulation.',hashes={str(p.relative_to(ROOT)):old.digest(p)for p in [Path(__file__),ROOT/'experiments/salvage_hand_followthrough.py',BASE,old.RIG,old.GLB,old.CAMERA]}))
 z=np.load(BASE);r,c,_,_=old.read_inputs();m=old.Model(r,c);G=z['R'].copy();P=z['position'].copy();cap=np.radians(18)
 for j in [15,21]:
  fore=r.heads[j]-r.heads[j-1]
  for f in range(120):
   w=float(ease((f-20)/25));desired=z['R'][f,j]
   # Pronation belongs to the forearm; maintain its endpoint direction exactly.
   compatible=align(desired@fore,P[f,j]-P[f,j-1])@desired
   G[f,j-1]=mix(z['R'][f,j-1],compatible,w)
   rv=Rotation.from_matrix(G[f,j-1].T@desired).as_rotvec();length=np.linalg.norm(rv)
   limited=G[f,j-1]@Rotation.from_rotvec(rv*min(1,cap/max(length,1e-12))).as_matrix()
   G[f,j]=mix(desired,limited,w)
 local=np.stack([G[:,j]if parent<0 else G[:,parent].transpose(0,2,1)@G[:,j]for j,parent in enumerate(r.parents)],1)
 with torch.no_grad():gg,pp,points,_=m.evaluate(torch.tensor(local),torch.tensor(P[:,0]))
 assert abs(pp.numpy()-P).max()<1e-8
 np.savez_compressed(OUT/'candidate.npz',R=G,local=local,position=P,points=points.numpy(),fps=24)
 metrics={}
 for name,rot in [('baseline',z['R']),('candidate',G)]:
  metrics[name]={str(j):{'max_relative_deg':float(np.degrees(np.linalg.norm(Rotation.from_matrix(rot[:,j-1].transpose(0,2,1)@rot[:,j]).as_rotvec(),axis=-1)).max()),'after45_max_deg':float(np.degrees(np.linalg.norm(Rotation.from_matrix(rot[45:,j-1].transpose(0,2,1)@rot[45:,j]).as_rotvec(),axis=-1)).max())}for j in [15,21]}
 metrics['fk_error']=float(abs(pp.numpy()-P).max());old.save(OUT/'wrist-audit.json',metrics)
if __name__=='__main__':main()
