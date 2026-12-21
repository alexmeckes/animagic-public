"""Compare the fixed-skin front-limb fit to the rejected baseline, without relaxing gates."""
from pathlib import Path
import numpy as np,json,hashlib
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_jump';OUT=BASE/'paw_orientation';OLD=BASE/'skeletal/fit'
r=np.load(BASE/'skeletal/rig_data.npz');x=r['verts_world'];H=np.ptp(x[:,2]);a=np.load(OLD/'evaluated.npz');b=np.load(OUT/'evaluated.npz');m0=np.load(OLD/'motion.npz');m1=np.load(OUT/'motion.npz');names=json.loads(str(r['bone_names']));front=[names.index('bone_'+str(i)) for i in range(9,17)];protected=[i for i in range(len(names)) if i not in front];assert np.array_equal(m0['root'],m1['root']) and np.array_equal(m0['angles'][:,protected],m1['angles'][:,protected]);fixed=(r['weights'][:,front].sum(1)==0);unchanged=float(abs(a['vertices'][:,fixed]-b['vertices'][:,fixed]).max());assert unchanged<1e-6
f=r['faces'];e=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);le=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1);e=e[le>1e-7];le=le[le>1e-7];paws={}
def orient(v,ids):
 rest=x[ids]-x[ids].mean(0);mat=[]
 for p in v[:,ids]:
  u,_,vt=np.linalg.svd(rest.T@(p-p.mean(0)));q=np.eye(3);q[2,2]=np.linalg.det(u@vt);mat.append((u@q@vt).T)
 return np.array(mat)
for name,side in [('front_left',1),('front_right',-1)]:
 region=(x[:,0]*side>.025)&(x[:,1]<-.06)&(x[:,2]<.06);core=region&(x[:,2]<.035);truth=orient(a['target'],core);vals={}
 for label,v in [('baseline',a['vertices']),('candidate',b['vertices'])]:
  R=orient(v,core);angle=np.rad2deg(Rotation.from_matrix(R@truth.transpose(0,2,1)).magnitude());toe=R@np.array([0,-1,0]);pitch=np.rad2deg(np.arctan2(toe[:,2],-toe[:,1]));use=region[e].all(1);ratio=np.linalg.norm(v[:,e[use,0]]-v[:,e[use,1]],axis=-1)/le[use];strain=np.percentile(abs(np.log(np.maximum(ratio,1e-8))),95);center=np.linalg.norm(v[:,region].mean(1)-a['target'][:,region].mean(1),axis=1)/H
  vals[label]=dict(orientation_error_degrees_p95=float(np.percentile(angle,95)),frame8_pitch_degrees=float(pitch[8]),center_p95_over_height=float(np.percentile(center,95)),edge_log_strain_p95=float(strain))
 paws[name]=vals
base=json.loads((OLD/'metrics.json').read_text());new=json.loads((OUT/'metrics.json').read_text());gates=dict(orientation=all(v['candidate']['orientation_error_degrees_p95']<=v['baseline']['orientation_error_degrees_p95']*.8 for v in paws.values()),paw_trajectory=all(v['candidate']['center_p95_over_height']<=v['baseline']['center_p95_over_height'] for v in paws.values()),paw_strain=all(v['candidate']['edge_log_strain_p95']<=v['baseline']['edge_log_strain_p95']*1.1 for v in paws.values()),whole_surface=new['surface_error_over_height']['p95']<=base['surface_error_over_height']['p95'],protected=unchanged<1e-6)
files=[BASE/'skeletal/rig_data.npz',OLD/'motion.npz',OLD/'evaluated.npz',OUT/'motion.npz',OUT/'evaluated.npz',OUT/'protocol.json']
report=dict(status='passed_targeted_checks' if all(gates.values()) else 'failed_targeted_checks',gates=gates,paws=paws,protected_vertices=int(fixed.sum()),protected_max_displacement=unchanged,whole_original_gates=new['gates'],root_and_unselected_joint_angles_exact=True,source_limits='Orientation targets are rigid approximations of distorted dense surfaces, not independently observed video joints. This tests amplification during fitting only; upstream toe curl and jump-height failure remain.',hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(OUT/'comparison-metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
