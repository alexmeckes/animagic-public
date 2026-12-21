"""Freeze one decoder-boundary projection experiment; never overwrite a run."""
from pathlib import Path
import hashlib,json,shutil,tarfile,sys,py_compile
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'experiments'))
from decoder_shape_guard import ShapeGuard
BASE=ROOT/'experiments/out/dog_actionmesh_turn_hop'
PRIOR=ROOT/'experiments/out/dog_turn_hop_shape'
OUT=ROOT/'experiments/out/dog_turn_hop_constrained'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=False)
 rr=json.loads((BASE/'run-record.json').read_text())
 prior=json.loads((PRIOR/'protocol.json').read_text())
 for n in ['input','source.mp4','image-space-trajectory.json']:(OUT/n).symlink_to(BASE/n,target_is_directory=(BASE/n).is_dir())
 for n in ['regions.npz','region-policy.json']:shutil.copy2(PRIOR/n,OUT/n)
 shutil.copytree(BASE/'checkpoint',OUT/'checkpoint')
 for name,src in [('baseline',BASE/'output'),('posthoc',PRIOR/'shape/output')]:
  dst=OUT/name/'output';dst.mkdir(parents=True)
  for n in ['deformations_vertices.npy','deformations_faces.npy']:shutil.copy2(src/n,dst/n)
 scripts=OUT/'scripts';scripts.mkdir()
 for n in ['shape_preserving_surface.py','decoder_shape_guard.py','run_turn_hop_constrained_gpu.py']:
  py_compile.compile(str(ROOT/'experiments'/n),doraise=True);shutil.copy2(ROOT/'experiments'/n,scripts/n)
 thresholds=dict(fraction_edges_over2=.05,fraction_edges_below_half=.05,fraction_triangles_below_tenth=.01)
 native=np.load(OUT/'checkpoint/anchor-native.npz');regions=dict(np.load(OUT/'regions.npz'))
 guard=ShapeGuard(native['vertices'],native['faces'],regions,thresholds)
 rigid=native['vertices']@Rotation.from_rotvec([.3,-.2,.4]).as_matrix().T+[.4,.2,-.1]
 rest=guard.measure(native['vertices']);control=guard.measure(rigid);damaged=guard.measure(native['vertices']*4)
 assert rest['passes'] and control['passes'] and not damaged['passes']
 assert not guard.measure(np.full_like(rigid,np.nan))['passes']
 frozen=[BASE/'source.mp4',BASE/'raw-motion-review.json',BASE/'workflow-review.json',BASE/'output/deformations_vertices.npy',BASE/'output/deformations_faces.npy',PRIOR/'shape/output/deformations_vertices.npy',PRIOR/'workflow-review.json',ROOT/'experiments/out/dog_actionmesh_hurdle_shape/shape/output/deformations_vertices.npy']
 protocol=dict(stage='Decoder-only GPU replay with CPU shape projection at each window boundary, before anchor reuse',path='Same beagle turning hop; novel-motion video reconstruction',representation='Dense recovered surface; no bones, skin or target transfer',hypothesis='Projecting each decoded window against the fixed clean opening before reuse reduces downstream tearing relative to identical posthoc projection.',parameters=prior['parameters'],anchor_gate=dict(thresholds=thresholds,max_edit_p95_over_height=.1,policy='Guard actual selected anchor before every window. Stop on failure; no replacement/freeze fallback. Full output remains diagnostic until source and three-view review.',scope='Experimental propagation guard, not universal quality thresholds; local bbox patches are not anatomy ground truth.'),upstream_hashes={n:sha(BASE/'upstream'/n) for n in ['pipeline.py','io/mesh_io.py','model/utils/storage.py','model/utils/timesteps.py','configs/actionmesh.yaml']},checkpoint_hashes={p.name:sha(p) for p in (OUT/'checkpoint').iterdir()},latent_item_hashes=rr['checkpoint']['latent_item_hashes'],baseline_output_hashes={n:sha(BASE/'output'/n) for n in ['deformations_vertices.npy','deformations_faces.npy']},script_hashes={p.name:sha(p) for p in scripts.iterdir()},frozen_inputs={str(p.relative_to(ROOT)):sha(p) for p in frozen},budget='One exact baseline replay, then one constrained decode. No new motion inference, anchor generation, video or parameter sweep. Worker timeout1800 seconds.',limits=['Soft local rigidity, not a hard stretch bound or collision constraint.','No source-image optimization is added; wrong motion can remain.','20 iterations may not converge.','Fixed first-write ownership and stride8; do not conflate with prior last-write experiment.','A blocked anchor is failure to complete, not a good animation.'])
 assert protocol['script_hashes']['shape_preserving_surface.py']==prior['scripts']['shape_preserving_surface.py']
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 (OUT/'local-controls.json').write_text(json.dumps(dict(rest=rest,rigid=control,stretched_4x=damaged,nonfinite_rejected=True,prior_solver_controls_sha256=sha(PRIOR/'controls.json')),indent=2)+'\n')
 with tarfile.open(OUT/'input.tar.gz','w:gz') as t:
  for n in ['protocol.json','checkpoint','scripts','regions.npz']:t.add(OUT/n,arcname=n)
 print('Frozen protocol and checkpoint; rigid, stretched and nonfinite gate controls passed.')
if __name__=='__main__':main()
