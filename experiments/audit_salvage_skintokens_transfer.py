"""Measure the actual transfer result under the already-frozen skeleton and poses."""
from dataclasses import replace
import json
import numpy as np
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.rig_quality import pose_sheet
from animagic.stages.motion_quality import sha256
from experiments.evaluate_salvage_skintokens import OUT, strain_metrics, dump
from experiments.evaluate_skintokens_seams import coincidence
from experiments.skintokens_seams import seam_surface

ref=load_rig(OUT/'evaluation_reference.npz');actual=load_rig(OUT/'post_transfer/rig_data.npz');rows=np.load(OUT/'post_transfer/prediction_rows.npy')
assert actual.bone_names==ref.bone_names
_,first=np.unique(rows,return_index=True)
for i in np.flatnonzero(np.bincount(rows)>1):
    assert np.allclose(actual.weights[rows==i],actual.weights[first[i]],atol=1e-7)
weights=actual.weights[first];rig=replace(ref,weights=weights)
m=np.load(OUT/'motion.npz');p=np.load(OUT/'probes.npz');regions=dict(np.load(OUT/'regions.npz'))
v=motion_vertices(rig,m['R'],m['t']);pv=motion_vertices(rig,p['R'],p['t'])
raw=dict(np.load(OUT/'prediction_raw.npz'));surface,_=seam_surface(raw['vertices'],raw['faces'],raw['skin']);inverse=surface['render_to_surface'];groups=[np.flatnonzero(inverse==i) for i in np.flatnonzero(np.bincount(inverse)>1)]
folder=OUT/'post_transfer_control';folder.mkdir(exist_ok=True)
np.savez_compressed(folder/'evaluated.npz',verts=v,probe_verts=pv,fps=60.)
pose_sheet(rig,{'verts':v[[0,7,14,21,28,35]],'names':['run '+str(i) for i in [0,7,14,21,28,35]],'front':np.array([0,-1,0])},folder/'run_sheet.png')
e={'run':strain_metrics(rig,v,regions),'probes':strain_metrics(rig,pv,regions),'seams':coincidence(weights,v,groups,rig.diag),
   'scope':'Actual post_transfer weights mapped through verified triangle corners; evaluated with the same frozen reference skeleton and motion, avoiding transform-roundoff confounds.',
   'glb_sha256':sha256(OUT/'post_transfer.glb')}
dump(folder/'evaluation.json',e);print(json.dumps(e,indent=2))
