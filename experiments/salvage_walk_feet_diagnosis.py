"""Frozen-motion leg/boot diagnosis; rigid proxies are counterfactuals, not repairs."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from experiments.salvage_goofy_fall import dump,sha
OUT=ROOT/'experiments/out/salvage_walk_feet_diagnosis';BASE=ROOT/'experiments/out/salvage_walk_arm_clearance';CHAR=ROOT/'runs/salvage-conditioned-tumble';WALK=ROOT/'experiments/out/salvage_walk_first'

def run():
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'metrics.json').exists(),'Preserve completed diagnosis'
 paths=[Path(__file__),BASE/'candidate.npz',CHAR/'rig/rig_data.npz',CHAR/'rig/rigged.glb',WALK/'reference.mp4',WALK/'stages.json',CHAR/'rig/turnaround/cameras.json',ROOT/'experiments/out/salvage_curve_fall/blender_render_audit.json']
 dump(OUT/'protocol.json',dict(path='video reconstruction, diagnostic after local arm repair; no new inference or skin fitting',hypothesis='Compare the unchanged skeleton and actual boot deformation with shape-preserving ankle-driven boot proxies. If rigid boots still have invalid floor behavior, skin deformation alone cannot explain the issue.',budget='One deterministic all-64-frame audit, no fitted animation or parameter sweep.',window='Model frames16..37 (source30..69) approximate repeated gait phase from the source. Entire clip also measured; this is not a measured contact interval or a certified loop.',regions='L/R boot: vertices dominated by foot/toe bones3/4 and7/8. Frozen region membership; misses calf-dominant boot cuff vertices.',counterfactual='Rigid foot proxy moves the whole rest boot by its current ankle rotation and position. Retains all leg motion; removes blending and independent toe bending. It is not observed ground truth or a deliverable bind.',additional_control='Per-frame best rigid fit of rest boot to actual boot separates shape change from overall position/orientation. Fitted shape diagnostic, not a motion repair.',floor='Rest mesh minimumZ. Actor root fixed; belt speed and source contact events unknown. No no-slip claim.',metrics='Per-side actual/rigid boot floor heights; sole tilt; ankle motion; best-rigid shape residual; actual edge stretch; full-clip and phase-window extrema; exact unchanged motion and neutral proxy control.',hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}))
 r=load_rig(CHAR/'rig/rig_data.npz');z=np.load(BASE/'candidate.npz');P=z['position'];G=z['R'];fps=float(z['fps']);dom=r.weights.argmax(1);cf=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);verts=np.einsum('tjab,njb->tna',G,cf)+np.einsum('nj,tja->tna',r.weights,P);floor=float(r.verts_arm[:,2].min());report={};arrays=dict(position=P,R=G,actual_vertices=verts,fps=fps)
 faces=r.faces;edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=1);edges,length=edges[length>1e-5],length[length>1e-5]
 for side,ankle,toe,thigh in [('L',3,4,1),('R',7,8,5)]:
  ids=np.flatnonzero(np.isin(dom,[ankle,toe]));rest=r.verts_arm[ids];actual=verts[:,ids];rigid=np.einsum('tab,nb->tna',G[:,ankle],rest-r.heads[ankle])+P[:,ankle,None];arrays[side+'_ids']=ids;arrays[side+'_rigid']=rigid
  a=rest-rest.mean(0);residual=[]
  for v in actual:
   b=v-v.mean(0);u,_,vt=np.linalg.svd(a.T@b);D=np.eye(3);D[-1,-1]=np.linalg.det(u@vt);fit=a@u@D@vt+v.mean(0);residual.append(np.linalg.norm(fit-v,axis=1))
  residual=np.array(residual);arrays[side+'_rigid_shape_residual']=residual
  inside=np.isin(edges,ids).all(1);e=edges[inside];stretch=np.linalg.norm(verts[:,e[:,0]]-verts[:,e[:,1]],axis=-1)/length[inside]
  up=G[:,ankle,:,2];tilt=np.degrees(np.arccos(np.clip(up[:,2],-1,1)));pitch=np.degrees(np.arctan2(up[:,1],up[:,2]));roll=np.degrees(np.arctan2(up[:,0],up[:,2]));rate=np.degrees(Rotation.from_matrix(G[1:,ankle]@G[:-1,ankle].swapaxes(-1,-2)).magnitude())*fps
  rows=[dict(frame=f,time=f/fps,actual_min_height=float(actual[f,:,2].min()-floor),rigid_min_height=float(rigid[f,:,2].min()-floor),ankle_height=float(P[f,ankle,2]-floor),sole_tilt_deg=float(tilt[f]),sole_forward_tilt_deg=float(pitch[f]),sole_lateral_tilt_deg=float(roll[f]),shape_residual_rms=float(np.sqrt(np.mean(residual[f]**2))),shape_residual_max=float(residual[f].max()),internal_edge_stretch_max=float(stretch[f].max()),internal_edge_stretch_p99=float(np.percentile(stretch[f],99))) for f in range(len(P))]
  scopes={}
  for label,sl in [('full',slice(None)),('step',slice(16,38))]:
   selected=rows[sl];ah=np.array([x['actual_min_height']for x in selected]);rh=np.array([x['rigid_min_height']for x in selected]);scopes[label]=dict(actual_min_height=float(ah.min()),actual_max_height=float(ah.max()),rigid_min_height=float(rh.min()),rigid_max_height=float(rh.max()),actual_below_floor_frames=int((ah<-.005).sum()),rigid_below_floor_frames=int((rh<-.005).sum()),sole_tilt_max_deg=float(tilt[sl].max()),shape_residual_rms=float(np.sqrt(np.mean(residual[sl]**2))),shape_residual_max=float(residual[sl].max()),edge_stretch_max=float(stretch[sl].max()),edge_stretch_p99=float(np.percentile(stretch[sl],99)))
  report[side]=dict(scopes=scopes,frames=rows,boot_vertex_count=len(ids),ankle_rotation_speed_max_deg_s=float(rate.max()),worst_actual_floor_frame=int(np.argmin(actual[:,:,2].min(1))),worst_rigid_floor_frame=int(np.argmin(rigid[:,:,2].min(1))),worst_shape_frame=int(np.argmax(residual.max(1))))
 neutral=np.einsum('jab,njb->na',np.repeat(np.eye(3)[None],22,axis=0),cf)+np.einsum('nj,ja->na',r.weights,r.heads)
 checks=dict(neutral_lbs_max_error=float(abs(neutral-r.verts_arm).max()),finite=bool(np.isfinite(verts).all()),root_travel=float(np.linalg.norm(np.ptp(P[:,0],axis=0))),candidate_sha256=sha(BASE/'candidate.npz'))
 assert checks['neutral_lbs_max_error']<1e-6 and checks['finite'];dump(OUT/'metrics.json',report);dump(OUT/'validation.json',checks);np.savez_compressed(OUT/'diagnostic.npz',**arrays)
 print(json.dumps({k:{a:b for a,b in v.items() if a!='frames'} for k,v in report.items()},indent=2))
if __name__=='__main__':run()
