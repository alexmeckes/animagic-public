"""Compare knee swivel in a fixed body-local pole frame; preserve frozen regions."""
from pathlib import Path
import json, sys, numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from animagic.rig import load_rig
P=Path(__file__).resolve().parents[1]/'experiments/out/spider_walk_v2/game-walk'
B=P/'clearance-body-stride';D=P/'stable-front-bends'
r=load_rig(B/'skintokens/calibrated/reimported-rig.npz')
chains=np.array([[r.bone_names.index(f'bone_{n+k}') for k in range(4)] for n in [27,31,35,39,11,15,19,23]])
baseline=np.load(B/'fit/motion.npz');candidate=np.load(D/'fit/motion.npz')
def poles(a):
    joints=a['position'][:-1,chains]
    axis=joints[:,:,2]-joints[:,:,0];axis/=np.linalg.norm(axis,axis=-1,keepdims=True)
    pole=joints[:,:,1]-joints[:,:,0];pole-=(pole*axis).sum(-1,keepdims=True)*axis
    pole/=np.linalg.norm(pole,axis=-1,keepdims=True)
    return axis,pole
_,original=poles(baseline)
local=np.einsum('fji,flj->fli',baseline['R'][:-1,0],original).mean(0)
local/=np.linalg.norm(local,axis=-1,keepdims=True)
reports={}
for name,a in [('baseline',baseline),('candidate',candidate)]:
    axis,pole=poles(a)
    ref=np.einsum('fij,lj->fli',a['R'][:-1,0],local)
    ref-=(ref*axis).sum(-1,keepdims=True)*axis;ref/=np.linalg.norm(ref,axis=-1,keepdims=True)
    angle=np.unwrap(np.arctan2((axis*np.cross(ref,pole)).sum(-1),(ref*pole).sum(-1)),axis=0)
    angle=np.degrees(angle)
    step=(np.roll(angle,-1,axis=0)-angle+180)%360-180
    reports[name]=dict(swivel_range_degrees=np.ptp(angle,axis=0).tolist(),swivel_travel_degrees=abs(step).sum(0).tolist(),max_swivel_step_degrees=abs(step).max(0).tolist())
rear=chains[[2,3,6,7]].ravel()
frozen=dict(root_translation_max_error=float(abs(candidate['root']-baseline['root']).max()),body_angle_max_error=float(abs(candidate['angles'][:,0]-baseline['angles'][:,0]).max()),rear_local_angle_max_error=float(abs(candidate['angles'][:,rear]-baseline['angles'][:,rear]).max()))
assert max(frozen.values())<1e-12
reports['frozen_regions']=frozen
reports['meaning']='Knee rotation around hip-ankle axis against a fixed body-local pole. Pose fit values; export/engine skin parity checked separately. No aesthetic acceptance implied.'
(D/'fit/front-bend-comparison.json').write_text(json.dumps(reports,indent=2)+'\n')
print(json.dumps(reports,indent=2))
