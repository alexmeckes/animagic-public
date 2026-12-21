"""Additional checks against the later existing anatomical bind and compression loss.

This does not fit or alter the learned prediction. The original frozen heat-bind
comparison remains in evaluation.json; this adds the later local bind as context.
"""
from dataclasses import replace
from pathlib import Path
import json,numpy as np
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.motion_quality import sha256
from experiments.conditioned_binding_audit import corner_rows
from experiments.evaluate_salvage_skintokens import strain_metrics,dump
from experiments.evaluate_skintokens_seams import patch_skin
from experiments.evaluate_skintokens_conditioned import OUT,save_rig


def main():
 ref=load_rig(OUT/'evaluation_reference.npz');source_path=Path('experiments/out/salvage_direct_run/anatomical/rig_data.npz');source=load_rig(source_path)
 rows,geometry=corner_rows(source.verts_world,source.faces,ref.verts_world,ref.faces,source.diag*1e-6)
 semantics=json.loads((OUT/'semantic_map.json').read_text());cols=[source.bone_names.index(semantics[n]) for n in ref.bone_names]
 w=source.weights[rows][:,cols]
 if np.max(abs(w.sum(1)-1))>1e-5:raise RuntimeError('Control lost a weighted bone')
 w/=w.sum(1,keepdims=True);rig=replace(ref,weights=w);m=np.load(OUT/'motion.npz');p=np.load(OUT/'probes.npz');regions=dict(np.load(OUT/'regions.npz'))
 v=motion_vertices(rig,m['R'],m['t']);pv=motion_vertices(rig,p['R'],p['t'])
 folder=OUT/'anatomical_top4';folder.mkdir(exist_ok=True);save_rig(folder/'rig_data.npz',rig)
 np.savez_compressed(folder/'evaluated.npz',verts=v,probe_verts=pv,fps=60.)
 exported=load_rig(OUT/'local_transfer/rig_data.npz');erows=np.load(OUT/'export_rows.npy');patch_skin(OUT/'local_transfer.glb',folder/'rigged.glb',exported,w[erows])
 dense=np.load(OUT/'conditioned_dense/evaluated.npz');four=np.load(OUT/'conditioned_top4/evaluated.npz');error={}
 for key in ['verts','probe_verts']:
  d=np.linalg.norm(four[key]-dense[key],axis=-1)/ref.diag*100;error[key]={'peak_pct_diag':float(d.max()),'p95_pct_diag':float(np.percentile(d,95)),'rms_pct_diag':float(np.sqrt(np.mean(d**2)))}
 data={'reason':'Compare the later anatomical bind as well as the initial heat bind; no learning or parameter selection.',
  'source_sha256':sha256(source_path),'source_geometry':geometry,'anatomical_control':{'run':strain_metrics(rig,v,regions),'probes':strain_metrics(rig,pv,regions)},
  'compression_error':error,'discarded_mass_peak':float((1-np.sort(ref.weights,axis=1)[:,-4:].sum(1)).max())}
 dump(OUT/'additional_controls.json',data);print(json.dumps(data,indent=2))

if __name__=='__main__':main()
