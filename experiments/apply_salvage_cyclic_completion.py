"""One frozen source-case evaluation, with original prepared rig and skin."""
from pathlib import Path
import json
import numpy as np
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.reference_motion import CyclicExemplar,fit_timing
from animagic.cyclic_completion import complete
from animagic.stages.track import load_tracks
from animagic.stages.motion_quality import sha256,check_export
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic.preview import preview
from animagic import bvh
root=Path('experiments/out/salvage_motion_prior');out=root/'source_completion';out.mkdir(exist_ok=False)
rigpath=Path('runs/salvage-pear/rig/rig_data.npz');rigged=rigpath.with_name('rigged.glb');cameras=rigpath.parent/'turnaround/cameras.json'
tracks=Path('runs/salvage-pear/concepts/the-stocky-biped-deckhand-runs-in-place-with-an--side_high--tex--loop/track/clip_00/tracks.npz')
baseline=Path('experiments/out/salvage_pipeline_restart/replay_baseline/motion.npz');prior=root/'robot_prior.npz'
paths=[rigpath,rigged,cameras,tracks,baseline,prior,Path('animagic/cyclic_completion.py'),Path('animagic/reference_motion.py')]
hashes={str(p.resolve()):sha256(p) for p in paths}
protocol={'hypothesis':'Complete absent limb motion from observed cyclic motion, preserving observed bone transforms exactly.', 'source_frames_inclusive':[84,167], 'frame_selection':'Previously selected steady interval; excludes initial T-pose/action transition.', 'pairs':[['L_Thigh','R_Thigh'],['L_Upperarm','R_Upperarm']], 'input_hashes':hashes,'timing':'Independent Robot reference fitted to accepted source tracks; no known-motion truth.', 'skin':'Original prepared Salvage skin, unchanged.', 'scope':'Diagnostic; loop, engine, and final visual acceptance not established.'}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
rig=load_rig(rigpath);cam=PinholeCamera.from_blender(json.loads(cameras.read_text())['cameras']['side_high']);d=load_tracks(tracks)
v={k:d[k][84:168] if k in ['tracks','visibility','observation_mask'] else d[k] for k in ['tracks','visibility','observation_mask','vert_idx']};v['cams']=cam
np.savez_compressed(out/'observations.npz',**{k:a for k,a in v.items() if k!='cams'},fps=24.)
_,_,timing=fit_timing(rig,CyclicExemplar(prior,rig),v,24.)
(out/'timing.json').write_text(json.dumps(timing,indent=2)+'\n');print('Timing',timing,flush=True)
z=np.load(baseline);R=z['R'][84:168];t=z['t'][84:168];R1,t1,report=complete(rig,R,t,[v],timing['period_frames'],protocol['pairs'])
(out/'completion.json').write_text(json.dumps(report,indent=2)+'\n');print('Changes',report,flush=True)
settings=Settings()
for name,rot,pos in [('baseline',R,t),('completed',R1,t1)]:
 dest=out/name;dest.mkdir();np.savez_compressed(dest/'motion.npz',R=rot,t=pos,fps=24.,bone_names=np.array(rig.bone_names));bvh.write(build_bvh(rig,rot,pos,24.),dest/'motion.bvh')
 result=export_skeletal(settings,rigged,dest/'motion.bvh',dest/'export',preview=False,bake_npz=dest/'export/bake.npz',log_dir=dest/'logs')
 quality=check_export(settings,rigpath,{'glb':result['out']},dest/'quality',frames=len(rot),fps=24.,playback=None,expected=dest/'export/bake.npz',first_frame=1)
 print(name,quality['status'],flush=True)
 preview(settings,result['out'],dest/'quality/glb_reimport.npz',Path('experiments/out/salvage_run_pilot/review/cameras.json'),dest/'review',fixed_cameras='experiments/out/salvage_run_pilot/review',views=('front','side_high','opposite'))
for p,h in hashes.items():assert sha256(p)==h,p
print('Finished',out,flush=True)
