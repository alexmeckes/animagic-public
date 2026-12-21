"""Separate transfer fidelity, paw orientation and transition shape on fresh bow."""
from pathlib import Path
import hashlib,json,numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_bow_ground';FIT=BASE/'skeletal/fit'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 r=np.load(BASE/'skeletal/rig_data.npz');x=r['verts_world'];H=float(np.ptp(x[:,2]));data=np.load(FIT/'evaluated.npz');f=r['faces'];e=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1);e=e[length>1e-7];length=length[length>1e-7];report={}
 def orientation(points,region):
  rest=x[region]-x[region].mean(0);out=[]
  for y in points[:,region]:
   u,_,vt=np.linalg.svd(rest.T@(y-y.mean(0)));q=np.eye(3);q[2,2]=np.linalg.det(u@vt);out.append((u@q@vt).T)
  return np.array(out)
 for name,sgn in [('front_left',1),('front_right',-1)]:
  base=(x[:,0]*sgn>.025)&(x[:,1]<-.06);regions={'core':base&(x[:,2]<.035),'full_paw':base&(x[:,2]<.06),'wrist_transition':base&(x[:,2]>=.035)&(x[:,2]<.10)}
  truth=orientation(data['target'],regions['core']);records={}
  for label,v in [('dense',data['target']),('skeletal',data['vertices'])]:
   details={}
   for key,region in regions.items():
    use=region[e].all(1);assert use.sum()>0
    strain=np.abs(np.log(np.maximum(np.linalg.norm(v[:,e[use,0]]-v[:,e[use,1]],axis=-1)/length[use],1e-8)))
    details[key]=dict(vertices=int(region.sum()),edges=int(use.sum()),edge_log_strain_p95=float(np.percentile(strain[1:],95)),per_frame_p95=np.percentile(strain,95,axis=1).tolist())
   R=orientation(v,regions['core']);toe=R@np.array([0,-1,0]);angle=np.rad2deg(Rotation.from_matrix(R@truth.transpose(0,2,1)).magnitude())
   details.update(pitch_degrees=np.rad2deg(np.arctan2(toe[:,2],-toe[:,1])).tolist(),orientation_error_to_dense_degrees_p95=float(np.percentile(angle[1:],95)),center_error_to_dense_over_height_p95=float(np.percentile(np.linalg.norm(v[:,regions['full_paw']].mean(1)-data['target'][:,regions['full_paw']].mean(1),axis=1)/H,95)))
   records[label]=details
  report[name]=records
 result=dict(paws=report,scope='Fresh-action fixed-skin diagnostics. Reported metrics do not establish anatomy, world floor or source-video 3D truth.',regions='Same original-world front quadrants and Z bands as prior wrist-transition audit; no per-action tuning.',skin_matches_trot=sha(BASE/'skeletal/rig_data.npz')==sha(ROOT/'experiments/out/dog_actionmesh/skintokens/paw_binding/rig_data.npz'),hashes={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'skeletal/rig_data.npz',FIT/'evaluated.npz',Path(__file__)]})
 (FIT/'paw-region-audit.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({n:{a:{r:d[r]['edge_log_strain_p95'] for r in ['core','full_paw','wrist_transition']} for a,d in v.items()} for n,v in report.items()},indent=2))
if __name__=='__main__':main()
