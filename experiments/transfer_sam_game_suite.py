"""Frozen first transfer and game packaging for reviewed fresh suite sources."""
from pathlib import Path
import argparse,json,sys
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from transfer_sam_salvage import transfer,head_rotation,skin,sha
from animagic.rotation_continuity import stabilize_axial_roll
from animagic.game_cycle import choose_cycle
BASE=ROOT/'experiments/out/sam_body4d';OUT=ROOT/'experiments/out/salvage_sam_game_suite'
def angles(a,b):return np.degrees(Rotation.from_matrix((a@b.transpose(0,2,1)).reshape(-1,3,3)).magnitude())
def landmarks(r,K):
 H=K[:,[9,10]].mean(1);N=K[:,69];ears=K[:,[3,4]].mean(1);d=np.zeros((len(K),22,3));d[:,0]=H
 for j,k in {1:9,2:11,3:13,5:10,6:12,7:14,13:5,14:7,15:62,19:6,20:8,21:41}.items():d[:,j]=K[:,k]
 d[:,4]=K[:,[15,16]].mean(1);d[:,8]=K[:,[18,19]].mean(1)
 for j in [9,10,11,16]:
  fraction=(r.heads[j,2]-r.heads[0,2])/(r.heads[16,2]-r.heads[0,2]);d[:,j]=H+fraction*(N-H)
 d[:,17]=N+.5*(ears-N)
 for clav,shoulder,k in [(12,13,5),(18,19,6)]:
  mid=K[:,[5,6]].mean(1);ratio=abs((r.heads[clav,0]-r.heads[0,0])/(r.heads[shoulder,0]-r.heads[0,0]));d[:,clav]=mid+ratio*(K[:,k]-mid)
 return d,H

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['walk','run','jump','use']);a=p.parse_args();s=BASE/('human-suite-'+a.action);o=OUT/a.action;o.mkdir(parents=True,exist_ok=True);assert not (o/'animation.npz').exists()
 review=json.loads((s/'human-review.json').read_text());assert review['proceed_to_diagnostic_transfer'] and review['raw_manifest_sha256']==sha(s/'raw-manifest.json')
 for n,digest in json.loads((s/'raw-manifest.json').read_text()).items():assert sha(s/n)==digest
 raw=[np.load(f) for f in sorted((s/'output/raw/1').glob('*.npz'))];r=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');meta=json.loads((s/'input.json').read_text());T=len(raw);fps=meta['fps'];height=float(np.ptp(r.verts_arm[:,2]));CZ=np.array([[1,0,0],[0,0,1],[0,-1,0]])
 K=np.stack([z['pred_keypoints_3d']+z['pred_cam_t'] for z in raw])@CZ.T;d,H=landmarks(r,K);R,P,V,audit=transfer(r,d,head_rotation(K),np.median(d[:12],axis=0),H)
 np.savez_compressed(o/'raw-transfer.npz',R=R,position=P,fps=fps,bone_names=r.bone_names)
 protocol=json.loads((OUT/'packaging-protocol.json').read_text());(o/'protocol.json').write_text(json.dumps(dict(**protocol,action=a.action,source_sha256=meta['sha256'],human_review_sha256=sha(s/'human-review.json'),rig_sha256=sha(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz')),indent=2)+'\n')
 # In-place is an explicit game-space conversion, not a claim of recovered world travel.
 delta=P[:,0,:2]-P[0,0,:2];P[:,:,:2]-=delta[:,None,:]
 rawR=R.copy();twist={}
 for j,c in [(14,15),(20,21)]:
  R[:,j],rep=stabilize_axial_roll(rawR[:,j],rawR[:,11],r.heads[c]-r.heads[j]);R[:,c]=R[:,j]@rawR[:,j].transpose(0,2,1)@rawR[:,c]
  twist[r.bone_names[j]]={'max_correction_deg':float(abs(rep['correction_degrees']).max()),'before_acceleration_rms':float(np.sqrt(np.mean(np.diff(rep['raw_twist_radians'],n=2)**2))),'after_acceleration_rms':float(np.sqrt(np.mean(np.diff(rep['smoothed_twist_radians'],n=2)**2)))}
 V=skin(r,R,P);lift=np.maximum(0,-V[:,:,2].min(1));P[:,:,2]+=lift[:,None];V[:,:,2]+=lift[:,None]
 np.savez_compressed(o/'full-action.npz',R=R,position=P,fps=fps,bone_names=r.bone_names)
 np.savez_compressed(o/'human.npz',vertices=(np.stack([z['pred_vertices']+z['pred_cam_t'] for z in raw])@CZ.T-H[0])@np.array(audit['constant_yaw_matrix']).T*audit['scale']+r.heads[0],faces=np.load(s/'output/faces.npy'),fps=fps)
 indices=np.arange(T);cycle=None
 if a.action in ['walk','run']:
  cycle=choose_cycle(R,P,height,64,(24,40) if a.action=='walk' else (14,26))
  start,end=cycle['start'],cycle['end']
  indices=np.r_[np.arange(start,end),start]
 np.savez_compressed(o/'animation.npz',R=R[indices],position=P[indices],fps=fps,bone_names=r.bone_names,source_indices=indices)
 report=dict(action=a.action,frames=T,fps=fps,height=height,transfer=audit,horizontal_root_removed_max=float(np.linalg.norm(delta,axis=-1).max()),floor_lift_max=float(lift.max()),floor_lift_step_max=float(abs(np.diff(lift)).max()),twist=twist,cycle=cycle,integer_floor_min=float(V[:,:,2].min()),scope='First full-action transfer plus frozen game packaging. No per-action pose fits. Source-specific loop bounds selected algorithmically, not hand edits. Contact and engine gates still required.')
 if a.action=='use':
  center=np.array([-.16,-.34,.58])*height;report['prop']=dict(button_center=center.tolist(),button_radius=.025*height,console_width=.17*height,console_depth=.14*height,source_registration='Fixed game prop proportions declared before recovery, not placed on recovered hand. Any reach mismatch remains a failure.')
 (o/'transfer-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['transfer','twist']},indent=2))
if __name__=='__main__':main()
