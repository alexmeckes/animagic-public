"""Verify direct-pose controls/provenance without approving anatomy or animation."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image

R=Path(__file__).resolve().parents[1]
P=R/'experiments/out/dog_turn_hop_direct_shapes'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    pr=json.loads((P/'protocol.json').read_text())
    manifest=json.loads((P/'manifest.json').read_text())
    for n,h in pr['frozen_inputs'].items():
        assert sha(R/n)==h,('baseline changed',n)
    for n,h in pr['input_hashes'].items():
        assert sha(P/n)==h,('input changed',n)
    for n,h in manifest.items():
        assert sha(P/n)==h,('retrieval mismatch',n)
    assert sha(P/'worker.py')==pr['worker_sha256']
    rr=json.loads((P/'run-record.json').read_text())
    assert rr['status']=='completed_needs_visual_review'
    assert rr['stage0_calls']==5 and rr['stage1_calls']==0 and rr['stage2_calls']==0
    assert [row['frame'] for row in rr['frames']]==pr['frames']==[0,16,17,18,19]
    assert json.loads((P/'opening-control.json').read_text())['passed']
    assert json.loads((P/'gpu-stop.json').read_text())['status']=='EXITED'
    for i in pr['frames']:
        a=np.load(P/f'independent/{i:04d}.npz')
        assert np.isfinite(a['vertices']).all() and a['faces'].min()>=0 and a['faces'].max()<len(a['vertices'])
    render=json.loads((P/'render-audit.json').read_text())
    assert all(max(vals.values())<1 for vals in render['screen_bound_fractions'].values())
    pictures=sorted(P.glob('comparison-*.png'))
    assert len(pictures)==30
    for path in pictures:
        with Image.open(path) as im:
            assert im.size==(1500,760)
            im.verify()
    result=dict(status='passed',frozen_files=len(pr['frozen_inputs']),remote_manifest_files=len(manifest),
        opening_exact=True,five_static_poses=True,validated_comparison_images=len(pictures),gpu_stopped=True,
        limits='Provenance, finite geometry and exact replay only; visual result is independent, no motion or game acceptance.')
    (P/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
