"""Actual Godot import and native-pose skin fidelity for the transferred rig."""
from pathlib import Path
import sys,json,subprocess,hashlib
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from transfer_sam_salvage import skin
OUT=ROOT/'experiments/out/raccoon_actionmesh_landmarks'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
probe=OUT/'godot-probe';probe.mkdir(exist_ok=True);(probe/'project.godot').write_text('config_version=5\n');binary=probe/'sample.bin'
with (probe/'run.log').open('w') as log:subprocess.run(['/opt/homebrew/bin/godot','--headless','--path',str(probe),'--script',str(ROOT/'experiments/sample_sam_game_action.gd'),'--',str(OUT/'raccoon-landmark-transfer.glb'),str(binary),'16','8','select_action','ActionMesh Sol landmarks - raccoon walk'],stdout=log,stderr=subprocess.STDOUT,check=True)
meta=json.loads(Path(str(binary)+'.json').read_text());r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');m=np.load(OUT/'motion.npz');rest=np.fromfile(str(binary)+'.rest.bin',dtype=np.float32).reshape(-1,3);distance,index=cKDTree(rest).query(r.verts_arm);actual=np.fromfile(binary,dtype=np.float32).reshape(meta['frames'],meta['vertices'],3);expected=skin(r,m['R'],m['position']);error=np.linalg.norm(actual[::2,index]-expected,axis=-1);height=float(np.ptp(r.verts_arm[:,2]));assert meta['frames']==61 and distance.max()<1e-5 and error.max()/height<.001
report=dict(status='passed_import_and_native_skin_fidelity',engine=meta['engine'],method=meta['method'],frames=meta['frames'],sample_fps=16,compared_native_frames=31,native_fps=8,rest_max_error=float(distance.max()),surface_max_error=float(error.max()),surface_max_error_over_height=float(error.max()/height),limits='Actual Godot AnimationPlayer poses and imported skin evaluated on CPU; not rendered gameplay/contact/loop validation.',hashes={'glb':sha(OUT/'raccoon-landmark-transfer.glb'),'motion':sha(OUT/'motion.npz')})
protocol=json.loads((OUT/'protocol.json').read_text())
for path,digest in protocol['hashes'].items():assert sha(ROOT/path)==digest,path
(OUT/'engine-roundtrip.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
