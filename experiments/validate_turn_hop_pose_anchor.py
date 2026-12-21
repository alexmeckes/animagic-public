"""Check frozen evidence, conversion gates, controls and retrieved artifacts."""
from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np
from PIL import Image
from turn_hop_pose_anchor_geometry import roundtrip_metrics

R = Path(__file__).resolve().parents[1]
P = R/'experiments/out/dog_turn_hop_pose_anchor'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    pr = json.loads((P/'protocol.json').read_text())
    for name, digest in pr['frozen_inputs'].items():
        assert sha(R/name)==digest, name
    for name, digest in pr['input_hashes'].items():
        assert sha(P/name)==digest, name
    assert sha(P/'worker.py')==pr['worker_sha256']
    manifest = json.loads((P/'manifest.json').read_text())
    for name, digest in manifest.items():
        assert sha(P/name)==digest, name
    record = json.loads((P/'run-record.json').read_text())
    assert record['status']=='completed_needs_visual_review' and record['original_latents_unchanged']
    assert json.loads((P/'gpu-stop.json').read_text())['status']=='EXITED'
    assert record['stage0_calls']==0
    assert record['encoder_calls']==(0 if pr.get('reuse_preflight') else 1)
    if pr.get('reuse_preflight'):
        assert record['reused_preflight_and_replay']
        assert json.loads((P/'resume/stage1-control.json').read_text())['max_absolute_error']==0
        assert sha(P/'encoded17.pt')==sha(P/'resume/encoded17.pt')
    target, decoded = np.load(P/'aligned17.npz'), np.load(P/'roundtrip17.npz')
    gate = roundtrip_metrics(target['vertices'], target['faces'], decoded['vertices'], decoded['faces'], pr['height'], pr['roundtrip_limits'])
    saved = json.loads((P/'anchor-gate.json').read_text())
    assert gate['passed']==saved['passed']
    for name in ['p95_over_height', 'p99_over_height', 'max_octant_p95_over_height', 'largest_component_area_fraction']:
        assert abs(gate[name]-saved[name])<1e-7, name
    if not gate['passed']:
        assert not record['stage1_windows'] and not record['stage2_decodes'] and not (P/'candidate-latents.pt').exists()
        assert record['result']=='stopped_at_anchor_roundtrip'
    else:
        assert len(record['stage1_windows'])==(2 if pr.get('reuse_preflight') else 3)
        assert len(record['stage2_decodes'])==2
        assert record['known_latents_preserved'] and record['context_sha256']==pr['context_sha256']
        for name in ['stage1-control.json', 'stage2-control.json']:
            assert json.loads((P/name).read_text())['passed']
        baseline, candidate = [np.load(P/n/'deformations_vertices.npy') for n in ['baseline', 'candidate']]
        assert baseline.shape==candidate.shape==(31, 19829, 3)
        assert np.array_equal(baseline[:16], candidate[:16])
        assert np.array_equal(np.load(P/'baseline/deformations_faces.npy'), np.load(P/'candidate/deformations_faces.npy'))
        supplied = np.load(P/'independent/0017.npz')
        assert np.array_equal(supplied['vertices'], decoded['vertices'])
        assert np.array_equal(supplied['faces'], decoded['faces'])
    images = list(P.glob('preflight-*.png'))
    assert len(images)==3
    for p in images:
        with Image.open(p) as image:
            image.verify()
    videos = []
    if gate['passed']:
        audit = json.loads((P/'render-audit.json').read_text())
        assert all(max(bounds)<1 for views in audit['candidate_screen_bound_fractions'].values() for bounds in views.values())
        for method in ['independent', 'tracked']:
            for view in ['x', 'minus_x', 'quarter']:
                frames = sorted((P/f'comparison-{method}-{view}-frames').glob('*.png'))
                assert len(frames)==31
                video = P/f'comparison-{method}-{view}.mp4'
                data = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                    '-show_entries','stream=width,height,r_frame_rate,nb_read_frames','-of','json',str(video)]))['streams'][0]
                assert data['width']==1500 and data['height']==750 and data['r_frame_rate']=='6/1' and data['nb_read_frames']=='31'
                with Image.open(video.with_suffix('.gif')) as gif:
                    assert gif.n_frames==31
                videos.append(video.name)
    result = dict(status='passed', frozen_sources=len(pr['frozen_inputs']), inputs=len(pr['input_hashes']),
        retrieved_artifacts=len(manifest), preflight_images=len(images), anchor_gate_passed=gate['passed'],
        validated_videos=videos,
        candidate_generated=gate['passed'], meaning='Artifact integrity and execution checks only; not visual acceptance or game export.')
    (P/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__=='__main__':
    main()
