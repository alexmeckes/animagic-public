"""One temporal arm-fit trial after SAM recovery and before Salvage transfer."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from animagic.pose_decode import decode_joints
from transfer_sam_salvage import skin,sha
B=ROOT/'experiments/out';S=B/'sam_body4d/human-jump-turn-trajectory-bounded';OLD=B/'salvage_sam_jump_opening_cleanup';O=B/'salvage_sam_jump_temporal_arms'
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
def accel(r):
 v=Rotation.from_matrix((r[1:]@r[:-1].transpose(0,1,3,2)).reshape(-1,3,3)).as_rotvec().reshape(len(r)-1,-1,3)
 return float(np.sqrt(np.mean(np.diff(v,axis=0)**2))),float(np.degrees(np.linalg.norm(v,axis=-1)).max())
def main():
 O.mkdir(exist_ok=True);assert not (O/'animation.npz').exists(),'Preserve existing trial'
 protocol=dict(hypothesis='Torso-relative sequence fitting removes brief recovered-arm reversals before rotation decoding while retaining source projection and fixed limb lengths.',method='One least-squares fit per arm, fixed-length unit segment directions, 3D fidelity sigma .08, projection sigma12px, torso-relative endpoint acceleration sigma .04, data weights from raw innovation clipped to [.25,1]. No target-arm smoothing.',budget='One fixed candidate, no parameter sweep or GPU inference',baseline_sha256=sha(OLD/'animation.npz'),baseline_preview_sha256=sha(OLD/'comparison.mp4'),source_manifest_sha256=sha(S/'raw-manifest.json'),script_sha256=sha(Path(__file__)),held_fixed='Latest candidate root, torso, head, legs and existing skin; exact source timing. Previous target arm smoothing is replaced, not stacked.',gates=dict(arm_acceleration_reduction=.3,max_source_projection_shift_px=35,projection_p95_px=18,max_source_joint_shift=.25,max_surface_shift=.18,max_arm_rotation_shift_deg=65,floor_tolerance=.0001),limits='Recovered projected landmarks are model priors, not independent image measurements; source visual review needed. Root/depth failure remains separate.')
 (O/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 raw=[np.load(p) for p in sorted((S/'output/raw/1').glob('*.npz'))];K=np.stack([z['pred_keypoints_3d'] for z in raw]).astype(float);C=np.stack([z['pred_cam_t'] for z in raw]);f=float(raw[0]['focal_length']);T=len(K);newK=K.copy()
 x=unit(K[:,5]-K[:,6]);down=K[:,[9,10]].mean(1)-K[:,[5,6]].mean(1);y=unit(down-(down*x).sum(-1)[:,None]*x);z=unit(np.cross(x,y));F=np.stack([x,y,z],-1)
 reports=[]
 for shoulder,elbow,wrist in [(5,7,62),(6,8,41)]:
  lens=np.median(np.stack([np.linalg.norm(K[:,elbow]-K[:,shoulder],axis=-1),np.linalg.norm(K[:,wrist]-K[:,elbow],axis=-1)],-1),0)
  relative=np.einsum('tji,tkj->tki',F,K[:,[elbow,wrist]]-K[:,shoulder,None])
  dirs=np.stack([unit(relative[:,0]),unit(relative[:,1]-relative[:,0])],1)
  innovation=np.zeros((T,2));innovation[1:-1]=np.linalg.norm(relative[1:-1]-(relative[:-2]+relative[2:])/2,axis=-1);weights=np.clip(1/(1+(innovation/.1)**2),.25,1)
  original=K[:,[elbow,wrist]]+C[:,None];uv=f*original[:,:,:2]/original[:,:,2,None]
  def points(a):
   u=unit(a.reshape(T,2,3));ep=u[:,0]*lens[0];wp=ep+u[:,1]*lens[1];return np.stack([ep,wp],1)
  def residual(a):
   rel=points(a);world=np.einsum('tij,tkj->tki',F,rel)+K[:,shoulder,None]+C[:,None];project=f*world[:,:,:2]/world[:,:,2,None]
   data=(rel-relative)*np.sqrt(weights[:,:,None])/.08;pixels=(project-uv)*np.sqrt(weights[:,:,None])/12
   norm=(np.linalg.norm(a.reshape(T,2,3),axis=-1)-1)*10
   per=np.concatenate([data.reshape(T,6),pixels.reshape(T,4),norm],1)
   temporal=np.diff(rel,n=2,axis=0)/.04
   return np.r_[per.ravel(),temporal.ravel()]
  sparsity=lil_matrix((T*12+(T-2)*6,T*6),dtype=int)
  for t in range(T):sparsity[t*12:(t+1)*12,t*6:(t+1)*6]=1
  for t in range(T-2):sparsity[T*12+t*6:T*12+(t+1)*6,t*6:(t+3)*6]=1
  fit=least_squares(residual,dirs.ravel(),jac_sparsity=sparsity.tocsr(),max_nfev=100,ftol=1e-6,xtol=1e-6,gtol=1e-6)
  rel=points(fit.x);world=np.einsum('tij,tkj->tki',F,rel)+K[:,shoulder,None];newK[:,[elbow,wrist]]=world
  delta=f*(world+C[:,None])[:,:,:2]/(world+C[:,None])[:,:,2,None]-uv
  reports.append(dict(shoulder=shoulder,elbow=elbow,wrist=wrist,lens=lens.tolist(),success=bool(fit.success),evaluations=fit.nfev,cost=float(fit.cost),projection_shift=np.linalg.norm(delta,axis=-1).tolist(),joint_shift=np.linalg.norm(world-K[:,[elbow,wrist]],axis=-1).tolist()))
 # Decode the new recovered-arm directions, reusing the original unmodified rest registration.
 rig=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');audit=json.loads((B/'salvage_sam_jump_turn/transfer-audit.json').read_text())['fall'];Q=np.array(audit['constant_yaw_matrix']);CZ=np.array([[1,0,0],[0,0,1],[0,-1,0]])
 # Existing target non-arm motion remains exact; only each arm's local rotations are replaced.
 base=np.load(OLD/'animation.npz');R=base['R'].copy();P=base['position'].copy();rawbase=np.load(B/'salvage_sam_jump_turn/fall-floor.npz')
 desired=rawbase['position'].copy();NK=(newK+C[:,None])@CZ.T@Q.T
 for sh,el,wr,a,b,c in [(5,7,62,13,14,15),(6,8,41,19,20,21)]:
  desired[:,b]=desired[:,a]+unit(NK[:,el]-NK[:,sh])*np.linalg.norm(rig.heads[b]-rig.heads[a])
  desired[:,c]=desired[:,b]+unit(NK[:,wr]-NK[:,el])*np.linalg.norm(rig.heads[c]-rig.heads[b])
 decoded=decode_joints(rig.heads,rig.parents,desired)
 for j in [13,14,15,19,20,21]:
  parent=rig.parents[j];local=decoded['R'][:,parent].transpose(0,2,1)@decoded['R'][:,j]
  R[:,j]=R[:,parent]@local;P[:,j]=P[:,parent]+np.einsum('tij,j->ti',R[:,parent],rig.heads[j]-rig.heads[parent])
 arms=[13,14,15,19,20,21];fixed=[i for i in range(22) if i not in arms];V=skin(rig,R,P);V0=skin(rig,base['R'],base['position'])
 prior=accel(base['R'][:,arms]);after=accel(R[:,arms]);proj=np.concatenate([np.array(d['projection_shift']).ravel() for d in reports]);joint=float(max(np.max(d['joint_shift']) for d in reports))
 rotation=float(np.degrees(Rotation.from_matrix((R@base['R'].transpose(0,1,3,2)).reshape(-1,3,3)).magnitude()).max());surface=float(np.linalg.norm(V-V0,axis=-1).max())
 checks=dict(solver_converged=all(d['success'] for d in reports),non_arm_motion_exact=np.array_equal(R[:,fixed],base['R'][:,fixed]) and np.array_equal(P[:,fixed],base['position'][:,fixed]),arm_acceleration_improved=after[0]<.7*prior[0],projection_bound=float(proj.max())<=35,projection_p95=float(np.percentile(proj,95))<=18,joint_bound=joint<=.25,surface_bound=surface<=.18,rotation_bound=rotation<=65,integer_floor=float(V[:,:,2].min())>=-.0001)
 report=dict(before=dict(arm_acceleration_rms=prior[0],max_arm_step_deg=prior[1]),after=dict(arm_acceleration_rms=after[0],max_arm_step_deg=after[1]),projection_max_px=float(proj.max()),projection_p95_px=float(np.percentile(proj,95)),joint_shift_max=joint,target_surface_shift_max=surface,target_rotation_shift_max_deg=rotation,integer_floor_min=float(V[:,:,2].min()),checks=checks,numeric_pass=all(checks.values()),arms=reports)
 np.savez_compressed(O/'recovered-arm-keypoints.npz',before=K,after=newK,camera_translation=C,torso_frames=F,fps=24.)
 np.savez_compressed(O/'animation.npz',R=R,position=P,bone_names=base['bone_names'],fps=24.)
 (O/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='arms'},indent=2))
if __name__=='__main__':main()
