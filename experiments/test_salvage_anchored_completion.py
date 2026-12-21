from pathlib import Path
import json,numpy as np
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.cyclic_completion import complete
from animagic.recovery_benchmark import score
from animagic.character_profile import descendants
from animagic.stages.motion_quality import sha256,evaluate_mesh
from animagic.stages.cleanup import motion_vertices
from animagic.stages.fit import build_bvh
from animagic import bvh
root=Path('experiments/out/salvage_motion_prior');out=root/'completion_anchored_benchmark';out.mkdir(exist_ok=False)
rig=load_rig('runs/salvage-pear/rig/rig_data.npz');cam=PinholeCamera.from_blender(json.loads(Path('runs/salvage-pear/rig/turnaround/cameras.json').read_text())['cameras']['side_high'])
truth=np.load('experiments/out/salvage_pipeline_restart/known_motion.npz');results={}
protocol={'hypothesis':'Keep observed recovery frozen; fill missing joint rotations from same-limb observed cycles, else mirrored observed counterpart at half-cycle phase. Period from independent Robot-template timing fit, not truth.', 'inputs':{str(p):sha256(p) for p in [Path('animagic/cyclic_completion.py'),root/'robot_prior.npz',root/'benchmark_registered/report.json']},'boundary_hypothesis':'Match observed residual pose and velocity at gap edges to remove direct-splice speed jumps.', 'scope':'New bounded algorithm after fixed-exemplar style regressions; no solver optimization, weight or threshold sweep.'}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
for case,old_case in [('observed','observed'),('gap_leg','gap'),('absent_leg','absent'),('absent_arm',None)]:
 p=root/'benchmark_registered'/case
 base=Path('experiments/out/salvage_pipeline_restart/benchmark_v2/baseline')/old_case if old_case else p/'baseline'
 z=np.load(base/'motion.npz');R,t=z['R'],z['t'];d=np.load(p/'observations.npz');view={k:d[k] for k in d.files};view['cams']=cam
 period=json.loads((p/'prior/action_prior.json').read_text())['timing']['period_frames']
 pairs=[['L_Thigh','R_Thigh']] if old_case else [['L_Upperarm','R_Upperarm']]
 R1,t1,report=complete(rig,R,t,[view],period,pairs)
 dest=out/case;dest.mkdir();np.savez_compressed(dest/'motion.npz',R=R1,t=t1,fps=24.,bone_names=np.array(rig.bone_names));bvh.write(build_bvh(rig,R1,t1,24),dest/'motion.bvh');(dest/'completion.json').write_text(json.dumps(report,indent=2)+'\n')
 affected=rig.weights[:,descendants(rig,pairs[0][1])].sum(1)>1e-6;T=len(R)
 before=score(rig,truth['R'][:T],truth['t'][:T],R,t,affected);after=score(rig,truth['R'][:T],truth['t'][:T],R1,t1,affected)
 q=evaluate_mesh(rig,dict(verts=motion_vertices(rig,R1,t1),faces=rig.faces,fps=24.,up='z'));(dest/'quality.json').write_text(json.dumps(q,indent=2)+'\n')
 results[case]={'baseline':before,'completed':after,'changes':report['changes'],'frozen_exact':report['frozen_bone_frames_exact']};print(case,results[case],flush=True)
(out/'report.json').write_text(json.dumps({'protocol':protocol,'results':results,'status':'evaluated_not_promoted'},indent=2)+'\n')
