"""Independent Robot run prior tested against withheld Soldier motion on Salvage."""
from pathlib import Path
import json,time
import numpy as np,torch
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.character_profile import descendants
from animagic.recovery import recover_views
from animagic.recovery_benchmark import score
from animagic.stages.motion_quality import sha256,evaluate_mesh
from animagic.stages.cleanup import motion_vertices
root=Path('experiments/out/salvage_motion_prior');out=root/'benchmark_registered';out.mkdir(exist_ok=False)
old=Path('experiments/out/salvage_pipeline_restart/benchmark_v2/baseline')
rigpath=Path('runs/salvage-pear/rig/rig_data.npz');rig=load_rig(rigpath);camera_path=Path('runs/salvage-pear/rig/turnaround/cameras.json');camera=PinholeCamera.from_blender(json.loads(camera_path.read_text())['cameras']['side_high'])
prior=root/'robot_prior.npz';truth_path=Path('experiments/out/salvage_pipeline_restart/known_motion.npz')
protocol={'hypothesis':'Fit timing of an independent complete run; use it to initialize recovery and regularize local rotations more strongly where observations are missing. No posture/strain loss.', 'prior_source':'RobotExpressive Running','truth_source':'Soldier Run; not used for prior or initialization','iterations_per_pass':150,'passes':2,'cases':['observed','gap_leg','absent_leg','absent_arm'],'reuse_baselines':str(old),'correction':'Remove constant exemplar root origin before fitting timing; preserves variation. Prior trial retained as benchmark.', 'promotion':'No default promotion from this single character/control; reject regressions.', 'inputs':{str(p):sha256(p) for p in [rigpath,camera_path,prior,truth_path,Path('animagic/reference_motion.py'),Path('animagic/recovery.py'),Path('animagic/stages/ik.py')]}}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');torch.set_num_threads(2);results={}
for case in protocol['cases']:
 base=old/({'observed':'observed','gap_leg':'gap','absent_leg':'absent','absent_arm':'observed'}[case]);z=np.load(base/'observations.npz');data={k:z[k].copy() for k in z.files};T=len(data['tracks']);fps=float(data['fps'])
 target='R_Upperarm' if case=='absent_arm' else 'R_Thigh';affected=rig.weights[:,descendants(rig,target)].sum(1)>1e-6
 if case=='absent_arm':
  cols=affected[data['vert_idx']];data['observation_mask'][:,cols]=False;data['tracks'][:,cols]=0
 path=out/case;path.mkdir();np.savez_compressed(path/'observations.npz',**data)
 def view():return dict(cams=camera,tracks=data['tracks'].copy(),vert_idx=data['vert_idx'],visibility=data['visibility'].copy(),observation_mask=data['observation_mask'].copy())
 if case=='absent_arm':
  print('BASELINE',case,flush=True);R0,t0,_=recover_views(rig,[view()],T,fps,path/'baseline',Settings(ik_iters=150,two_pass=True,cleanup='none',hard_track_rejections=True),np.array([0,-1,0]))
 else:
  z=np.load(base/'motion.npz');R0,t0=z['R'],z['t']
 print('PRIOR',case,flush=True)
 R,t,_=recover_views(rig,[view()],T,fps,path/'prior',Settings(ik_iters=150,two_pass=True,cleanup='none',hard_track_rejections=True,action_prior=prior),np.array([0,-1,0]))
 truth=np.load(truth_path);before=score(rig,truth['R'][:T],truth['t'][:T],R0,t0,affected);after=score(rig,truth['R'][:T],truth['t'][:T],R,t,affected)
 q=evaluate_mesh(rig,dict(verts=motion_vertices(rig,R,t),faces=rig.faces,fps=fps,up='z'));(path/'quality.json').write_text(json.dumps(q,indent=2)+'\n')
 results[case]={'baseline':before,'prior':after,'delta':{k:after[k]-before[k] for k in before},'timing':json.loads((path/'prior/action_prior.json').read_text())['timing'],'quality_status':q['status']}
 (out/'results.partial.json').write_text(json.dumps(results,indent=2)+'\n');print(case,json.dumps(results[case]),flush=True)
for p,h in protocol['inputs'].items():assert sha256(p)==h,p
report={'status':'evaluated_not_promoted','protocol':protocol,'results':results}
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
