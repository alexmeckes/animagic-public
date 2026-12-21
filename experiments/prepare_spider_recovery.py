"""Freeze reviewed spider foreground frames and the cached ActionMesh worker."""
from pathlib import Path
import os
import hashlib,json,shutil,tarfile
R=Path(__file__).resolve().parents[1];P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(R/'experiments/out/spider_walk')));O=P/'recovery'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert json.loads((P/'source-review.json').read_text())['gpu_decision']=='proceed'
O.mkdir(exist_ok=False);shutil.copytree(P/'input',O/'input');shutil.copy2(R/'experiments/run_spider_actionmesh_gpu.py',O/'worker.py')
source=R/'experiments/out/dog_predictor_adapter/protocol.json';known=json.loads(source.read_text())
pr=dict(character='Spider',fps=6,frames=31,seed=44,stage0_steps=100,stage1_steps=30,stage1_stride=15,stage2_stride=15,pipeline_sha256=known['upstream_hashes']['actionmesh/pipeline.py'],worker_sha256=sha(O/'worker.py'),input_hashes={p.name:sha(p) for p in sorted((O/'input').glob('*.png'))},frozen_inputs={str(p.relative_to(R)):sha(p) for p in [P/'source.mp4',P/'source-review.json',P/'input-provenance.json',R/'experiments/run_spider_actionmesh_gpu.py']},representation='Raw fixed-topology ActionMesh recovery; not original mesh or rigged animation.',policy='Frozen upstream model. No dog adapter or hidden filtering. Save anchor and temporal latents before standard tracked decode.')
(O/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
with tarfile.open(O/'input.tar.gz','w:gz') as t:
 for n in ['input','protocol.json','worker.py']:t.add(O/n,arcname=n)
print('Spider raw recovery prepared.')
