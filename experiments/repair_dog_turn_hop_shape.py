"""One frozen ARAP shape-repair trial on the rejected turning-hop recovery."""
from pathlib import Path
import sys,json,hashlib,time,shutil
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.shape_preserving_surface import ShapeFit
OUT=ROOT/'experiments/out/dog_turn_hop_shape'
BASE=ROOT/'experiments/out/dog_actionmesh_turn_hop'
PRIOR=ROOT/'experiments/out/dog_actionmesh_hurdle_shape'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')

def main():
 OUT.mkdir(exist_ok=False);start=time.monotonic()
 old=json.loads((PRIOR/'protocol.json').read_text());settings=old['parameters']
 assert sha(ROOT/'experiments/shape_preserving_surface.py')==old['script_hashes']['shape_preserving_surface.py']
 baseline=OUT/'baseline/output';baseline.mkdir(parents=True)
 for n in ['deformations_vertices.npy','deformations_faces.npy']:shutil.copy2(BASE/'output'/n,baseline/n)
 for n in ['input','source.mp4','image-space-trajectory.json']:(OUT/n).symlink_to(BASE/n,target_is_directory=(BASE/n).is_dir())
 source_files=[BASE/'output/deformations_vertices.npy',BASE/'output/deformations_faces.npy',BASE/'source.mp4',BASE/'raw-motion-review.json',BASE/'workflow-review.json',PRIOR/'protocol.json',PRIOR/'control.json',PRIOR/'shape/output/deformations_vertices.npy']
 write('protocol.json',dict(path='Novel-motion AI-video reconstruction, same original beagle turning hop',stage='Local shape repair after ActionMesh, before original mesh transfer or rig fitting',
  hypothesis='The earlier local-rigidity repair can reduce severe surface stretching while retaining the recovered action.',parameters=settings,
  reference='Same-topology intact frame-zero ActionMesh recovery, not the original textured model. No new original-mesh registration or transfer.',
  frozen_inputs={str(p.relative_to(ROOT)):sha(p) for p in source_files},
  scripts={n:sha(ROOT/'experiments'/n) for n in ['shape_preserving_surface.py','repair_dog_turn_hop_shape.py']},
  budget='One full31-frame fit with unchanged earlier settings. No sweeps, heading correction, temporal smoothing, video generation or cloud GPU inference.',
  control='Reuse hash-matched earlier rigid/bent-tube evaluation; additionally verify rigid equivariance and unchanged rest on this dog topology.',
  review='All31 frames from both sides and quarter view. Compare source pose, local paws/tail/torso, whole-body shape, corrections and temporal steps. Low strain cannot waive a wrong pose or a self-crossing mesh.',
  limits=['Soft shape prior, not hard edge length, volume, collision or anatomical constraints.','Fixed vertex IDs may already have lost anatomical correspondence.','Intact recovery opening differs from original dog; no original proportions guarantee.','20-iteration budget can stop short of convergence.','No calibrated3D source motion or contacts.'],
  representation='Dense recovered surface only, no skeleton, skin or game export'))
 v=np.load(baseline/'deformations_vertices.npy');f=np.load(baseline/'deformations_faces.npy');assert len(v)==31
 r=v[0];lo=r.min(0);hi=r.max(0);extent=hi-lo;mid=(lo+hi)/2
 masks={'whole':np.ones(len(r),bool),'tail_upper_rear':(r[:,1]>lo[1]+.8*extent[1])&(r[:,2]>lo[2]+.65*extent[2]),'torso_middle':(r[:,1]>lo[1]+.35*extent[1])&(r[:,1]<lo[1]+.75*extent[1])&(r[:,2]>lo[2]+.3*extent[2])&(r[:,2]<lo[2]+.65*extent[2])}
 for part in ['front','hind']:
  for side in ['positive_x','negative_x']:
   masks[part+'_'+side]=(r[:,2]<lo[2]+.2*extent[2])&((r[:,1]<mid[1]) if part=='front' else (r[:,1]>mid[1]))&((r[:,0]>mid[0]) if side=='positive_x' else (r[:,0]<mid[0]))
 assert all(m.sum()>20 for m in masks.values());np.savez(OUT/'regions.npz',**masks)
 write('region-policy.json',dict(scope='Fixed approximate opening-bbox surface patches, not joints or semantic ground truth.',counts={n:int(m.sum()) for n,m in masks.items()},bounds=[lo.tolist(),hi.tolist()]))
 solver=ShapeFit(r,f,**settings);np.savez(OUT/'constraint-graph.npz',edges=solver.edges,weights=solver.w)
 Q=Rotation.from_rotvec([.3,-.2,.4]).as_matrix();target=r@Q.T+[.4,.2,-.1];check,stats=solver.fit(target)
 error=float(abs(check-target).max());assert error<1e-8
 write('controls.json',dict(actual_dog_rigid_max_coordinate_error=error,fit=stats,previous_control=json.loads((PRIOR/'control.json').read_text()),previous_control_sha256=sha(PRIOR/'control.json'),unchanged_solver=True))
 output=OUT/'shape/output';output.mkdir(parents=True);result=[];records=[]
 for i,target in enumerate(v):
  y,stat=solver.fit(target);assert np.isfinite(y).all()
  if i==0:assert abs(y-target).max()<1e-8;y=target.copy()
  result.append(y);records.append(dict(frame=i,**stat));print('fit',i,stat,flush=True)
 np.save(output/'deformations_vertices.npy',np.asarray(result,np.float32));np.save(output/'deformations_faces.npy',f)
 write('run-record.json',dict(status='completed_pending_review',elapsed_seconds=time.monotonic()-start,frames=records,constraint_edges=len(solver.edges),parameters=settings,cloud_gpu_runs=0))
 print('Complete',flush=True)
if __name__=='__main__':main()
