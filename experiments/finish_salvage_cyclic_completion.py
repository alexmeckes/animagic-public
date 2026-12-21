"""Resume only exports/reviews after the missing opposite-camera key interrupted preview."""
from pathlib import Path
import json,numpy as np
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.cyclic_completion import complete
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export,sha256
from animagic.preview import preview
from animagic import bvh
out=Path('experiments/out/salvage_motion_prior/source_completion');rigpath=Path('runs/salvage-pear/rig/rig_data.npz');rig=load_rig(rigpath);settings=Settings();cameras=Path('experiments/out/salvage_run_pilot/review/cameras.json')
z=np.load('experiments/out/salvage_pipeline_restart/replay_baseline/motion.npz');R=z['R'][84:168];t=z['t'][84:168];z=np.load(out/'observations.npz');v={k:z[k] for k in z.files};v['cams']=PinholeCamera.from_blender(json.loads(cameras.read_text())['cameras']['side_high'])
period=json.loads((out/'timing.json').read_text())['period_frames'];protocol=json.loads((out/'protocol.json').read_text())
for p,h in protocol['input_hashes'].items():assert sha256(p)==h,p
R1,t1,report=complete(rig,R,t,[v],period,protocol['pairs']);assert report==json.loads((out/'completion.json').read_text())
dest=out/'completed';dest.mkdir(exist_ok=False);np.savez_compressed(dest/'motion.npz',R=R1,t=t1,fps=24.,bone_names=np.array(rig.bone_names));bvh.write(build_bvh(rig,R1,t1,24.),dest/'motion.bvh')
result=export_skeletal(settings,rigpath.with_name('rigged.glb'),dest/'motion.bvh',dest/'export',preview=False,bake_npz=dest/'export/bake.npz',log_dir=dest/'logs')
quality=check_export(settings,rigpath,{'glb':result['out']},dest/'quality',frames=84,fps=24.,playback=None,expected=dest/'export/bake.npz',first_frame=1)
print('Completed quality',quality['status'],flush=True)
preview(settings,result['out'],dest/'quality/glb_reimport.npz',cameras,dest/'review',fixed_cameras=cameras.parent,views=('front','side_high','opposite'))
# Regenerate the baseline preview manifest with the complete three-view camera set.
dest=out/'baseline';preview(settings,dest/'export/animated.glb',dest/'quality/glb_reimport.npz',cameras,dest/'review',fixed_cameras=cameras.parent,views=('front','side_high','opposite'))
print('Finished previews',flush=True)
