from pathlib import Path
import json,shutil,numpy as np
from animagic.cyclic_completion import complete
from animagic.rig import load_rig
from animagic.stages.motion_quality import sha256
from animagic.workflow import apply_workflow,record_review
root=Path('experiments/out/salvage_motion_prior');source=root/'source_completion';rigpath=Path('runs/salvage-pear/rig/rig_data.npz');rig=load_rig(rigpath)
# Verify final implementation against all frozen final numerical outputs.
verified=[]
for case in ['observed','gap_leg','absent_leg','absent_arm','source']:
 if case=='source':
  before=source/'baseline/motion.npz';obs=source/'observations.npz';dest=source/'anchored';report=json.loads((dest/'completion.json').read_text())
 else:
  old={'observed':'observed','gap_leg':'gap','absent_leg':'absent'}.get(case)
  before=Path('experiments/out/salvage_pipeline_restart/benchmark_v2/baseline')/old/'motion.npz' if old else root/'benchmark_registered'/case/'baseline/motion.npz'
  obs=root/'benchmark_registered'/case/'observations.npz';dest=root/'completion_anchored_benchmark'/case;report=json.loads((dest/'completion.json').read_text())
 z=np.load(before);v=np.load(obs);view={k:v[k] for k in v.files};R,t,new=complete(rig,z['R'],z['t'],[view],report['period_frames'],report['pairs']);expected=np.load(dest/'motion.npz')
 assert np.array_equal(R,expected['R']) and np.array_equal(t,expected['t']),case
 verified.append(case)
implementation=source/'implementation_final';implementation.mkdir(exist_ok=True)
files=['animagic/cyclic_completion.py','animagic/completion.py','animagic/reference_motion.py','animagic/stages/ik.py','animagic/stages/contact_cleanup.py','animagic/character_profile.py','animagic/rig.py']
for f in files:shutil.copy2(f,implementation/f.replace('/','__'))
verification={'cases':verified,'result':'Exact R/t reproduction with final implementation','implementation':{f:sha256(f) for f in files},'tests':{'command':'.venv/bin/python -m pytest -q','passed':133}}
(source/'implementation_verification.json').write_text(json.dumps(verification,indent=2)+'\n')
for name in ['baseline','completed','anchored']:
 dest=source/name;quality=json.loads((dest/'quality/report.json').read_text());inputs=[rigpath,rigpath.with_name('rigged.glb'),source/'protocol.json',source/'observations.npz',source/'timing.json',dest/'motion.npz',dest/'quality/report.json',dest/'review/preview.json']
 if name=='anchored':inputs += [source/'implementation_verification.json',source/'anchored_evaluation.json',source/'anchored_review/manifest.json',Path('profiles/salvage-source-cyclic-completion.json'),dest/'completion.json']
 summary={'status':'needs_review','quality':{'status':quality['status'],'report':str(dest/'quality/report.json')},'rig_qualification':{'status':'needs_review','report':'experiments/out/salvage_pipeline_restart/qualification/report.json'},'candidate_export':{'glb':str(dest/'export/animated.glb'),'bvh':str(dest/'motion.bvh')},'export':{},'source_frames':[84,167],'fps':24,'uncertainties':['Single-view depth and observed donor pose remain unresolved.','Original skin remains unqualified; no loop or target-engine acceptance.']}
 apply_workflow(summary,dest,inputs);(dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 for stage,decision,reason in [('motion','rejected','Sampled front/side phases and consecutive opposite-view frames still show overly spread arms; completion propagates the incorrect donor posture.'),('deformation','rejected','Original boots remain distorted; technical penetration and strain checks fail. Final anchored source increases far-leg strain from 127.04% to 138.42%.' if name=='anchored' else 'Original skin still fails ground penetration and leg strain checks.'),('visual','rejected','Codex inspected actual-export phase sheets; this is not a convincing completed run. No user acceptance is attributed.'),('playback','needs_review','Normal and half-speed videos decode, but this is a steady excerpt; no seamless loop, subframe or target-engine validation.')]:
  record_review(dest,stage,decision,'Codex',reason)
manifest={'status':'implemented_experimental_source_rejected','character':'Original Salvage deckhand','final_candidate':str(source/'anchored/export/animated.glb'),'comparison':str(source/'anchored_review/comparison.mp4'),'benchmark':str(root/'completion_anchored_benchmark/report.json'),'source_evaluation':str(source/'anchored_evaluation.json'),'verification':str(source/'implementation_verification.json'),'workflow':str(source/'anchored/workflow.json'),'tests_passed':133,'default_promoted':False,'next_action':'Isolate the observed arm 3D pose before propagating it; preserve motion for separate binding tests.'}
(root/'completion.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
