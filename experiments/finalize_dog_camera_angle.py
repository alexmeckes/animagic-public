"""Bind the paired camera trial review to its verified artifacts."""
from pathlib import Path
import hashlib
import json

R = Path(__file__).resolve().parents[1]
P = R/'experiments/out/dog_camera_angle'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    validation = json.loads((P/'validation.json').read_text())
    assert validation['status']=='passed'
    visual = json.loads((P/'visual-review.json').read_text())
    assert visual['status'] in ['rejected', 'needs_review', 'accepted_for_further_diagnosis']
    assert visual['user_acceptance'] is None
    for name, digest in visual['reviewed_artifact_hashes'].items():
        assert sha(P/name)==digest, ('stale visual evidence', name)
    files = [p for p in P.rglob('*') if p.is_file() and not p.is_symlink()
             and p.suffix in ['.json', '.npz', '.npy', '.pt', '.png', '.jpg', '.py', '.mp4', '.gif']
             and p.name not in ['workflow-review.json', 'progress.json']]
    record = json.loads((P/'run-record.json').read_text())
    gpu_stop = json.loads((P/'gpu-stop.json').read_text())
    assert gpu_stop['status']=='EXITED'
    review = dict(summary=dict(technical_status='passed', status=visual['status'], export=False),
        technical_status_meaning='Integrity and execution controls passed; see separate visual/geometry quality decisions.',
        reviewer='Codex agent', user_acceptance=None, baseline_rejection_preserved=True, default_promotion=False,
        representation='Diagnostic mesh recovery, not a rigged animation. SkinTokens remains the final-delivery rig.',
        services=dict(backend='RunPod cached ActionMesh',stage0_generations=record['anchor_generations'],
            stage1_sequences=record['stage1_calls'],stage2_decodes=record['stage2_calls'],
            new_rig_fits=0,new_skin_predictions=0,new_ai_videos=0,gpu_stop=gpu_stop),
        visual_review=visual, artifact_hashes={str(p.relative_to(P)):sha(p) for p in files},
        implementation_hashes={str(p.relative_to(R)):sha(p) for p in (R/'experiments').glob('*dog_camera*.py')})
    (P/'workflow-review.json').write_text(json.dumps(review, indent=2)+'\n')
    assert all(sha(P/name)==digest for name,digest in review['artifact_hashes'].items())
    print('Sealed', len(files), 'artifacts; export remains false.')


if __name__=='__main__':
    main()
