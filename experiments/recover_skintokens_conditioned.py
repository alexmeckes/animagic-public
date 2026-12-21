"""Recover transfer locally after the saved prediction's upstream armature lookup failed."""
from pathlib import Path
import json
import numpy as np
from animagic.rig import load_rig
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.stages.motion_quality import sha256
from experiments.conditioned_binding_audit import corner_rows
from experiments.pose_weight_compression import truncate
from experiments.evaluate_salvage_skintokens import dump

OUT=Path('experiments/out/salvage_skintokens_conditioned');SOURCE=Path('experiments/out/salvage_direct_run/heat_islands')

def main():
 raw=dict(np.load(OUT/'prediction_raw.npz'));source=load_rig(SOURCE/'rig_data.npz');native=load_rig(OUT/'raw_native/rig_data.npz')
 a=raw['vertices'];b=source.verts_world
 if a.shape!=b.shape:raise RuntimeError('Cannot establish original source row alignment')
 am=a.mean(0);bm=b.mean(0);u,_,vt=np.linalg.svd((a-am).T@(b-bm));Q=vt.T@u.T
 scale=float(np.sum(((a-am)@Q.T)*(b-bm))/np.sum((a-am)**2));aligned=(a-am)@Q.T*scale+bm
 if np.linalg.norm(aligned-b,axis=1).max()>source.diag*1e-6:raise RuntimeError('Source row similarity is not exact')
 rows,geometry=corner_rows(aligned,raw['faces'],source.verts_world,source.faces,source.diag*1e-6)
 cols=[int(n[5:]) for n in native.bone_names]
 if np.max(abs(raw['joints'][cols]-native.heads))>1e-6:raise RuntimeError('Unexpected native skeleton coordinates')
 w=raw['skin']/raw['skin'].sum(1,keepdims=True)
 data=OUT/'local_transfer.npz'
 np.savez_compressed(data,verts=source.verts_world,weights=truncate(w)[rows][:,cols],bone_names=np.array(native.bone_names),
  heads=(native.heads-am)@Q.T*scale+bm,tails=(native.tails-am)@Q.T*scale+bm,rest_rot=Q@native.rest_rot,parents=native.parents)
 report=run_script(Settings(),str(Path('experiments/blender_bind_conditioned').resolve()),input=str(SOURCE/'rigged.glb'),data=str(data),out=str(OUT/'local_transfer.glb'),blend=str(OUT/'local_transfer.blend'),log_path=OUT/'local_transfer.log')
 dump(OUT/'local_transfer.json',{'report':report,'source_geometry':geometry,'similarity':{'scale':scale,'rotation':Q.tolist(),'source_center':am.tolist(),'target_center':bm.tolist()},
  'reason':'Upstream transfer used an armature data name to find an object and failed. Saved native export and raw dense prediction recovered; no additional generation.',
  'upstream_job':'failed_after_prediction_during_transfer','input_hashes':{str(p):sha256(p) for p in [OUT/'prediction_raw.npz',OUT/'raw_native.glb',SOURCE/'rigged.glb',Path(__file__),Path('experiments/blender_bind_conditioned.py')]}})

if __name__=='__main__':main()
