"""One anatomy-based support correction on the frozen fresh heat bind; no motion fit."""
from pathlib import Path
import json,numpy as np
from animagic.rig import load_rig
from animagic.stages.motion_quality import sha256
root=Path('experiments/out/salvage_direct_run');src=root/'heat_islands';out=root/'anatomical';out.mkdir(exist_ok=False)
r=load_rig(src/'rig_data.npz');W=r.weights.copy();ix={n:i for i,n in enumerate(r.bone_names)};v=r.verts_arm;x,y,z=v.T

def smooth(a,b,q):
 u=np.clip((q-a)/(b-a),0,1);return u*u*(3-2*u)

# Rest-anatomy zones are based on the declared ankle, knee and hip, not run poses.
ankle=r.heads[ix['L_Foot'],2];knee=r.heads[ix['L_Calf'],2];hip=r.heads[ix['L_Thigh'],2];width=abs(r.heads[ix['L_Thigh'],0])
for side,sign in [('L',1),('R',-1)]:
 # Fold toe skin onto the boot. A shoe remains a rigid component under toe curl.
 W[:,ix[side+'_Foot']]+=W[:,ix[side+'_Toe']];W[:,ix[side+'_Toe']]=0
 lateral=smooth(-width*.25,width*.25,sign*x)
 below_crotch=1-smooth(knee,knee+.07,z)
 W[:,[ix[side+'_'+n] for n in ['Thigh','Calf','Foot']]]*=((1-below_crotch)+below_crotch*lateral)[:,None]
 W[:,ix[side+'_Calf']]*=(1-smooth(knee,knee+.075,z))*(1-smooth(knee-.04,knee,z)*(1-smooth(width*.25,width*.7,abs(x))))
 W[:,ix[side+'_Foot']]*=1-smooth(ankle+.025,ankle+.09,z)
 for name in ['Thigh','Calf','Foot']:W[:,ix[side+'_'+name]]*=1-smooth(hip,hip+.08,z)
# Preserve rigid sole support with a smooth transition above the ankle.
boot=1-smooth(ankle-.015,ankle+.045,z);W*=1-boot[:,None]
W[:,ix['L_Foot']]+=boot*(x>=0);W[:,ix['R_Foot']]+=boot*(x<0)
missing=W.sum(1)<1e-12
if missing.any():raise ValueError('Anatomical support removed all weights')
# Renormalize the retained heat evidence; no per-frame skin or strain optimization.
W/=W.sum(1,keepdims=True);order=np.argsort(-W,axis=1)[:,:4];clean=np.zeros_like(W);np.put_along_axis(clean,order,np.take_along_axis(W,order,1),axis=1);clean/=clean.sum(1,keepdims=True)
np.savez_compressed(out/'weights.npz',verts=r.verts_world,weights=clean,bone_names=np.array(r.bone_names))
(out/'protocol.json').write_text(json.dumps({'source':str(src/'rigged.glb'),'source_sha256':sha256(src/'rigged.glb'),'parameters_from_rest':{'ankle_z':float(ankle),'knee_z':float(knee),'hip_z':float(hip),'hip_half_width':float(width)},'hypothesis':'Suppress anatomically inappropriate calf support at the crotch, opposite-leg support below crotch, and rigid-boot contamination; preserve surface and skeleton.','training_motion':None,'changed_vertices':int(np.any(abs(clean-r.weights)>1e-7,axis=1).sum())},indent=2)+'\n')
