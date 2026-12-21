"""Freeze independent spatial decoding without generating new motion."""
from pathlib import Path
import json,hashlib,shutil,tarfile,py_compile
R=Path(__file__).resolve().parents[1];B=R/'experiments/out/dog_actionmesh_turn_hop';P=R/'experiments/out/dog_turn_hop_latent_shapes'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 P.mkdir(exist_ok=False);shutil.copytree(B/'checkpoint',P/'checkpoint')
 for n in ['input','source.mp4']:(P/n).symlink_to(B/n,target_is_directory=(B/n).is_dir())
 (P/'baseline').symlink_to(B/'output',target_is_directory=True)
 worker=R/'experiments/run_turn_hop_latent_shapes_gpu.py';py_compile.compile(str(worker),doraise=True);shutil.copy2(worker,P/'worker.py')
 rr=json.loads((B/'run-record.json').read_text())
 frozen=[B/'source.mp4',B/'raw-motion-review.json',B/'workflow-review.json',B/'output/deformations_vertices.npy',B/'output/deformations_faces.npy',R/'experiments/out/dog_turn_hop_constrained/workflow-review.json']
 pr=dict(path='Same beagle turning hop, novel-motion video reconstruction',stage='Independent spatial decoding of frozen StageI latents, bypassing StageII vertex displacement',hypothesis='Compare independent per-frame shapes with the torn fixed-topology recovery to locate shape prediction versus correspondence failure.',representation='Separate untextured meshes with changing topology; not a rig or usable game animation',triposg_commit='fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c',bounds=[-1.005,-1.005,-1.005,1.005,1.005,1.005],octree_depth=9,precision='Original spatial decoder float16; cast StageI float32 predictions only for this decoder, preserve originals',opening_control=dict(max_nn_p95_over_height=.025,max_bounds_difference_over_height=.025,description='Sampling-tolerant control after original seed44 mesh preprocessing. Stop if opening shape mismatch exceeds2.5% height; also inspect visually.'),checkpoint_hashes={p.name:sha(p) for p in (P/'checkpoint').iterdir()},latent_item_hashes=rr['checkpoint']['latent_item_hashes'],worker_sha256=sha(worker),frozen_inputs={str(p.relative_to(R)):sha(p) for p in frozen},budget='One31-frame spatial decode, no generation or parameter sweep;1800-second worker timeout.',review='All31 poses versus source and raw recovery from opposing sides and quarter view. Preserve raw geometry, including detached parts. No frame-dependent scaling, alignment, smoothing, or shape repair.',limits=['Independent meshes have no consistent vertex IDs; do not compute rest-edge strain across them.','Spatial decoding is a diagnostic readout, not latent ground truth.','Float16 readout and surface extraction can introduce error; opening control does not prove every novel pose decodes perfectly.','No inference about calibrated root travel, floor, contacts or game delivery.'])
 (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
 with tarfile.open(P/'input.tar.gz','w:gz') as tar:
  for n in ['protocol.json','checkpoint','worker.py']:tar.add(P/n,arcname=n)
 print('Prepared frozen31-frame spatial-decoding diagnostic.')
if __name__=='__main__':main()
