"""Verify every action in the combined GLB against its frozen skinned motion."""
from pathlib import Path
import json,sys,subprocess
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from transfer_sam_salvage import skin,sha
O=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'experiments/out/salvage_sam_game_suite';rig=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');H=float(np.ptp(rig.verts_arm[:,2]));results={};(O/'godot_probe').mkdir(exist_ok=True);(O/'godot_probe/project.godot').write_text('config_version=5\n')
for action in ['idle','walk','run','jump','use']:
 p=O/action/'combined-engine.bin'
 z=np.load(O/action/'animation.npz');fps=int(z['fps']);samplefps=max(48,fps);stride=samplefps//fps
 subprocess.run(['godot','--headless','--path',str(O/'godot_probe'),'--script',str(ROOT/'experiments/sample_sam_game_action.gd'),'--',str(O/'salvage-game-suite.glb'),str(p),str(samplefps),str(fps),'select_action',action],check=True)
 meta=json.loads(Path(str(p)+'.json').read_text());actual=np.fromfile(p,np.float32).reshape(meta['frames'],meta['vertices'],3);rest=np.fromfile(str(p)+'.rest.bin',np.float32).reshape(-1,3);dist,idx=cKDTree(rest).query(rig.verts_arm)
 expected=skin(rig,z['R'],z['position']);shape_match=len(actual[::stride])==len(expected)
 error=float(np.linalg.norm(actual[::stride,idx]-expected,axis=-1).max()) if shape_match else None
 results[action]=dict(duration=meta['duration'],frames=meta['frames'],shape_match=shape_match,surface_error=error,rest_error=float(dist.max()),passed=bool(shape_match and dist.max()<1e-5 and error/H<.001))
report=dict(asset_sha256=sha(O/'salvage-game-suite.glb'),actions=results,passed=all(r['passed'] for r in results.values()),limits='Combined export roundtrip at every native key, sampled at max(48,native_fps); contact/collision decisions remain in individual engine reviews.')
(O/'combined-engine-review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
