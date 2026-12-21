"""Freeze a reviewed coordinate-corrected preflight; reuse original latent bytes."""
from pathlib import Path
import hashlib,json,shutil,tarfile
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_predictor_adapter';A=P.with_name(P.name+'_preflight_raw')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
assert not (P/'remote-job.json').exists()
pr=json.loads((A/'protocol.json').read_text());run=json.loads((A/'run-record.json').read_text())
assert run['encoder_calls']==31 and run['optimizer_steps']==0 and not run['preflight_numeric_passed']
assert sha(A/'encoded-poses.pt')==sha(P/'encoded-poses.pt')
for n,h in json.loads((A/'manifest.json').read_text()).items():assert sha(A/n)==h,n
shutil.copy2(R/'experiments/run_dog_predictor_adapter_gpu.py',P/'worker.py')
shutil.copy2(R/'experiments/actionmesh_grid_coordinates.py',P/'actionmesh_grid_coordinates.py')
pr['resume']=dict(original_attempt=str(A.relative_to(R)),original_protocol_sha256=sha(A/'protocol.json'),original_record_sha256=sha(A/'run-record.json'),spatial_weights_sha256=run['spatial_weights_sha256'],reused_encoded_poses_sha256=sha(P/'encoded-poses.pt'),change='Only preflight readout coordinates corrected analytically: actual grid504 vs nominal512. No latent or threshold changes. Candidate and baseline AI readouts both retain original raw coordinate convention to isolate adapter.')
pr['budget']='Technical resume: zero encodes, analytic sphere control, same64 adapter steps and two AI windows/eight readouts as original plan. Worker cap2700s. No sweep.'
pr['worker_sha256']=sha(P/'worker.py')
for n in ['protocol.json','run-record.json','manifest.json','encoded-poses.pt','roundtrip-gates.json']:
 pr['frozen_inputs'][str((A/n).relative_to(R))]=sha(A/n)
for n in ['encoded-poses.pt','roundtrip-gates.json','actionmesh_grid_coordinates.py','paired-data-control.json','preflight-render-audit.json']:
 pr['input_hashes'][n]=sha(P/n)
reviewed=list((P/'preflight').glob('*.npz'))+list(P.glob('review-preflight-*.jpg'))+[P/'preflight-render-audit.json',P/'roundtrip-gates.json']
for p in reviewed:pr['input_hashes'][str(p.relative_to(P))]=sha(p)
write(P/'protocol.json',pr)
write(P/'training-decision.json',dict(run_training=True,reviewer='Codex agent',user_acceptance=None,protocol_sha256=sha(P/'protocol.json'),reviewed_artifact_hashes={str(p.relative_to(P)):sha(p) for p in reviewed},finding='Five poses inspected in x, minus_x and quarter views. Coherent limbs, ears, tail and torso preserved; no new fragmentation. Known fit anatomy remains a limitation. Numeric gates unchanged and pass after analytic extraction-coordinate correction. Analytic GPU sphere control additionally required before training.'))
with tarfile.open(P/'input.tar.gz','w:gz') as t:
 names=set(pr['input_hashes'])|{'protocol.json','worker.py','training-decision.json'}
 for n in sorted(names):t.add(P/n,arcname=n)
print('Resume frozen; reviewed preflight, unchanged latent bytes, same training budget.')
