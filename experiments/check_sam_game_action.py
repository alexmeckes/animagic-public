"""Actual Godot skin playback, loop seam, floor and declared interaction checks."""
from pathlib import Path
import sys,json,subprocess,argparse,os
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from animagic import vcache
from transfer_sam_salvage import skin,sha

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['walk','run','jump','use','control']);a=p.parse_args();O=ROOT/'experiments/out/salvage_sam_game_suite'/a.action;probe=O.parent/'godot_probe';probe.mkdir(exist_ok=True);(probe/'project.godot').write_text('config_version=5\n');r=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');z=np.load(O/'animation.npz');H=float(np.ptp(r.verts_arm[:,2]));binary=O/'engine.bin';loop=a.action in ['walk','run']
 cmd=['godot','--headless','--path',str(probe),'--script',str(ROOT/'experiments/sample_sam_game_action.gd'),'--',str(O/(a.action+'.glb')),str(binary),'48','24']
 if loop:cmd.append('loop_test')
 subprocess.run(cmd,check=True);meta=json.loads(Path(str(binary)+'.json').read_text());actual=np.fromfile(binary,np.float32).reshape(meta['frames'],meta['vertices'],3);rest=np.fromfile(str(binary)+'.rest.bin',np.float32).reshape(-1,3);dist,idx=cKDTree(rest).query(r.verts_arm);assert dist.max()<1e-5,'Rest correspondence failure';V=actual[:,idx];expected=skin(r,z['R'],z['position']);count=len(expected);keyerror=float(np.linalg.norm(V[:2*(count-1)+1:2]-expected,axis=-1).max());floor=V[:,:,2].min(1)
 # Complete-triangle arm/body surface regions include mixed boundaries.
 dom=r.weights.argmax(1);regions={}
 for name,bones in [('left_arm',[12,13,14,15]),('right_arm',[18,19,20,21])]:regions[name]=np.flatnonzero(np.isin(dom[r.faces],bones).any(1)).tolist()
 regions['body']=np.flatnonzero((~np.isin(dom[r.faces],[12,13,14,15,18,19,20,21])).any(1)).tolist()
 _,weld=np.unique(np.round(r.verts_arm,6),axis=0,return_inverse=True);groups=weld[r.faces].tolist();contract=dict(regions=regions,collision_pairs=[['left_arm','body'],['right_arm','body']],coincident_face_groups=groups)
 (O/'collision-contract.json').write_text(json.dumps(contract)+'\n');vcache.save(O/'engine-cache.npz',V,r.faces,fps=48,up='z')
 subprocess.run(['/Applications/Blender.app/Contents/MacOS/Blender','-b','-t','6','--python',str(ROOT/'animagic/blender/measure_intersections.py'),'--','--cache',str(O/'engine-cache.npz'),'--contract',str(O/'collision-contract.json'),'--out',str(O/'intersections.json')],check=True,env={**os.environ,'PYTHONPATH':str(ROOT)})
 collision=json.loads((O/'intersections.json').read_text());report=dict(action=a.action,engine=meta,asset_sha256=sha(O/(a.action+'.glb')),rest_correspondence_max=float(dist.max()),key_surface_roundtrip_error=keyerror,height=H,floor_min=float(floor.min()),floor_penetration_fraction_height=max(0,float(-floor.min()/H)),collision_coverage=collision['coverage'],checks=dict(engine_keys_match=keyerror/H<.001,floor_clear=max(0,float(-floor.min()/H))<=.005,arm_body_crossings=bool(collision['passed'])),limits=['Declared complete-triangle arm/body intersections; rest-coincident adjacency excluded','Within-arm folds, whole-volume containment and continuous collision not measured','In-place foot support requires virtual treadmill/world speed; floor clearance alone is not no-slip acceptance'])
 # Diagnostic sole patches and virtual-belt consistency; no independent contact truth.
 feet={};centers=[];support=[]
 for name,bones in [('left',[3,4]),('right',[7,8])]:
  ids=np.flatnonzero(r.weights[:,bones].sum(1)>.5);patch=ids[r.verts_arm[ids,2]<=np.percentile(r.verts_arm[ids,2],20)]
  center=V[:,patch].mean(1);height=V[:,ids,2].min(1);contact=height<.01*H;velocity=np.diff(center,axis=0)*48;valid=contact[1:]&contact[:-1]
  belt=np.median(velocity[valid,:2],axis=0) if valid.any() else np.zeros(2)
  spread=float(np.percentile(np.linalg.norm(velocity[valid,:2]-belt,axis=-1),95)/H) if valid.any() else None
  feet[name]=dict(sole_vertices=len(patch),support_fraction=float(contact.mean()),inferred_belt_velocity_xy=belt.tolist(),support_speed_spread_p95_heights_per_second=spread)
  centers.append(center);support.append(contact)
 both_clear=~support[0]&~support[1]
 report['feet']=dict(regions=feet,both_clear_fraction=float(both_clear.mean()),limits='Fixed low sole patches with skin-weight anatomical membership. Height-derived contact and inferred belt speed are diagnostic priors, not independently verified no-slip.')
 report['checks']['both_feet_have_support']=all(d['support_fraction']>.05 for d in feet.values())
 if a.action=='walk':report['checks']['walking_continuous_support']=bool(not both_clear.any())
 if a.action=='run':report['checks']['running_has_airborne_samples']=bool(both_clear.any())
 if a.action=='jump':
  report['feet']['flight_window_both_clear_fraction']=float(both_clear[70:102].mean())
  report['checks']['visible_jump_flight']=bool(both_clear[70:102].mean()>.5)
  report['feet']['settled_both_supported_fraction']=float((support[0][144:]&support[1][144:]).mean())
  report['checks']['jump_settled_both_supported']=bool((support[0][144:]&support[1][144:]).all())
 if a.action=='use':
  report['feet']['both_supported_fraction']=float((support[0]&support[1]).mean())
  report['feet']['sole_xy_span_fraction_height']=[float(np.linalg.norm(np.ptp(c[:,:2],axis=0))/H) for c in centers]
  report['checks']['use_both_feet_supported']=bool((support[0]&support[1]).all())
 audit=json.loads((O/'transfer-audit.json').read_text())
 if loop:
  length=(count-1)*2;repeat=float(np.linalg.norm(V[:length]-V[length:2*length],axis=-1).max());acc=np.linalg.norm(np.diff(V,n=2,axis=0),axis=-1).max(1);seams=[length-1,2*length-1];mask=np.ones(len(acc),bool)
  for i in seams:mask[max(0,i-2):i+3]=False
  reference=float(np.percentile(acc[mask],95));peak=float(max(acc[max(0,i-2):i+3].max() for i in seams));ratio=peak/max(reference,1e-8);cycle=audit['cycle']
  report['loop']=dict(repeated_surface_error=repeat,seam_acceleration_ratio=ratio,original_boundary_rotation_max_deg=cycle['original_boundary_rotation_max_deg'],original_boundary_joint_distance_fraction_height_max=cycle['original_boundary_joint_distance_fraction_height_max'])
  report['checks'].update(loop_repeats=repeat/H<.001,loop_original_phase_match=cycle['original_boundary_rotation_max_deg']<=10 and cycle['original_boundary_joint_distance_fraction_height_max']<=.02,loop_velocity_continuity=ratio<=1.5)
 if a.action=='use':
  center=np.array(audit['prop']['button_center']);ids=np.flatnonzero(r.weights[:,21]>.5);distance=np.linalg.norm(V[:,ids]-center,axis=-1).min(1);contact=distance[70:114];report['interaction']=dict(hand='R_Hand',button_center=center.tolist(),contact_nearest_surface_distance_max=float(contact.max()),contact_nearest_surface_distance_min=float(contact.min()),criterion='Nearest hand surface within button radius plus .015H during reviewed source press-hold interval; no finger inference')
  report['checks']['button_contact']=float(contact.max())<audit['prop']['button_radius']+.015*H
 report['technical_status']='passed_available_checks' if all(report['checks'].values()) else 'failed_checks';report['status']='needs_visual_and_transition_review'
 (O/'engine-review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['engine','collision_coverage']},indent=2))
if __name__=='__main__':main()
