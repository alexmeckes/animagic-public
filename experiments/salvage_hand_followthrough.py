"""One bounded wrist/reach polish on the authored collapse, with support frozen."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import salvage_landmark_fall as old
BASE=ROOT/'experiments/out/salvage_collapse_fall/default.npz'
OUT=ROOT/'experiments/out/salvage_hand_followthrough'
def ease(x):
    x=np.clip(x,0,1);return x*x*x*(10+x*(-15+6*x))
def align(a,b):
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b);v=np.cross(a,b);s=np.linalg.norm(v)
    if s<1e-12:return np.eye(3)
    return Rotation.from_rotvec(v/s*np.arctan2(s,np.dot(a,b))).as_matrix()
def mix(a,b,w):
    return a@Rotation.from_rotvec(Rotation.from_matrix(a.T@b).as_rotvec()*w).as_matrix()
def main():
    OUT.mkdir(exist_ok=False)
    old.save(OUT/'protocol.json',dict(date='2026-09-13',hypothesis='Later palm preparation, wrist flex during reach, and small side-to-side timing differences reduce mechanical paddle motion while freezing support.',path='Local authored-motion polish on existing SkinTokens rig; no video fit or remote inference.',budget='One fixed candidate; no parameter sweep.',fixed='All non-arm skeleton transforms and all arm transforms from source frame49 onward. Existing skin, rig, source and cameras.',change='Right reach delayed by at most1.5frames during frames20..49; analytic two-bone IK with shortest-arc roll preservation. Hand orientation follows forearm with 12deg/8deg flex, transitions to existing flat contact orientation by49.',limits='No finger bones: fixed finger pose remains. Timing and wrist flex are authored priors, not new video evidence. Generalization and engine qualification unknown.',hashes={str(p.relative_to(ROOT)):old.digest(p)for p in [Path(__file__),BASE,old.RIG,old.GLB,old.CAMERA,old.SOURCE,old.OUT/'annotations.json']}))
    z=np.load(BASE);r,cam,_,_=old.read_inputs();m=old.Model(r,cam);G=z['R'].copy();P=z['position'].copy();t=np.arange(120);armids=[13,14,15,19,20,21]
    timing={}
    for side,j,delay,flex in [(1,13,0.,12.),(-1,19,1.5,8.)]:
        lag=delay*ease((t-20)/12)*(1-ease((t-40)/9));query=t-lag;timing[str(j)]=query.tolist()
        wrist=np.stack([np.interp(query,t,z['position'][:,j+2,k])for k in range(3)],-1)
        for f in range(20,49):
            shoulder=P[f,j];oldelbow=z['position'][f,j+1];oldwrist=z['position'][f,j+2]
            upper=r.heads[j+1]-r.heads[j];fore=r.heads[j+2]-r.heads[j+1];a=np.linalg.norm(upper);b=np.linalg.norm(fore)
            axis=wrist[f]-shoulder;dist=np.linalg.norm(axis);axis/=dist;d=np.clip(dist,abs(a-b)+1e-5,a+b-1e-5)
            along=(a*a-b*b+d*d)/(2*d);height=np.sqrt(max(1e-12,a*a-along*along))
            bend=oldelbow-shoulder;bend-=axis*np.dot(bend,axis);bend/=np.linalg.norm(bend)
            elbow=shoulder+along*axis+height*bend;target=shoulder+d*axis
            G[f,j]=align(oldelbow-shoulder,elbow-shoulder)@z['R'][f,j]
            G[f,j+1]=align(oldwrist-oldelbow,target-elbow)@z['R'][f,j+1]
            P[f,j+1]=elbow;P[f,j+2]=target
            # Wrist flex occurs during reach, and is gone before fixed support.
            flexion=flex*ease((f-20)/10)*(1-ease((f-38)/11))
            following=G[f,j+1]@Rotation.from_euler('y',side*flexion,degrees=True).as_matrix()
            prepare=ease((f-(36 if side==1 else 38))/(49-(36 if side==1 else 38)))
            desired=mix(following,z['R'][49,j+2],prepare)
            G[f,j+2]=mix(z['R'][f,j+2],desired,ease((f-20)/8))
    local=np.stack([G[:,j]if parent<0 else G[:,parent].transpose(0,2,1)@G[:,j]for j,parent in enumerate(r.parents)],1)
    with torch.no_grad():checkG,checkP,points,_=m.evaluate(torch.tensor(local),torch.tensor(P[:,0]))
    assert abs(checkG.numpy()-G).max()<1e-8 and abs(checkP.numpy()-P).max()<1e-8
    unchanged=[j for j in range(22)if j not in armids]
    assert np.array_equal(G[:,unchanged],z['R'][:,unchanged]) and np.array_equal(P[:,unchanged],z['position'][:,unchanged])
    assert np.array_equal(G[49:],z['R'][49:]) and np.array_equal(P[49:],z['position'][49:])
    np.savez_compressed(OUT/'candidate.npz',local=local,R=G,position=P,points=points.numpy(),fps=24)
    old.save(OUT/'generation-audit.json',dict(non_arm_exact=True,support49_onward_exact=True,fk_max_error=float(abs(checkP.numpy()-P).max()),rotation_determinant_max_error=float(abs(np.linalg.det(G)-1).max()),source_query_times=timing,maximum_right_lag_frames=float(max(t-np.array(timing['19'])))))
if __name__=='__main__':main()
