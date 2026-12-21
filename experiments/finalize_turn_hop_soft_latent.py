"""Bind the explicit agent review to the actual soft-latent trial artifacts."""
from pathlib import Path
import hashlib
import json

R = Path(__file__).resolve().parents[1]
P = R/'experiments/out/dog_turn_hop_soft_latent'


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
    attempts = [record]
    gpu_sessions = [json.loads((P/'gpu-stop.json').read_text())]
    if record.get('reused_preflight_and_replay'):
        prior = P.with_name(P.name+'_attempt1')
        attempts.insert(0, json.loads((prior/'run-record.json').read_text()))
        gpu_sessions.insert(0, json.loads((prior/'gpu-stop.json').read_text()))
    assert all(r['status']=='EXITED' for r in gpu_sessions)
    review = dict(summary=dict(technical_status='passed', status=visual['status'], export=False),
        technical_status_meaning='Integrity and execution controls passed; see separate visual/geometry quality decisions.',
        reviewer='Codex agent', user_acceptance=None, baseline_rejection_preserved=True, default_promotion=False,
        representation='Diagnostic mesh recovery, not a rigged animation. SkinTokens remains the final-delivery rig.',
        services=dict(backend='RunPod cached ActionMesh', stage0_generations=sum(r['stage0_calls'] for r in attempts),
            mesh_encoder_calls=0,
            stage1_windows=sum(len(r['stage1_windows']) for r in attempts),
            stage2_decodes=sum(len(r['stage2_decodes']) for r in attempts), rig_fits=0, optimizer_steps=sum(len(r['optimizer_steps']) for r in attempts), weights_changed=False,
            gpu_sessions=gpu_sessions),
        visual_review=visual, artifact_hashes={str(p.relative_to(P)):sha(p) for p in files},
        referenced_artifact_hashes={str(p.relative_to(P)):sha(p) for p in P.rglob('*') if p.is_file() and p.is_symlink()},
        implementation_hashes={str(p.relative_to(R)):sha(p) for p in list((R/'experiments').glob('*turn_hop_soft_latent*.py'))+[R/'experiments/soft_latent_geometry.py',R/'experiments/check_soft_latent_geometry.py']})
    (P/'workflow-review.json').write_text(json.dumps(review, indent=2)+'\n')
    assert all(sha(P/name)==digest for name,digest in review['artifact_hashes'].items())
    assert all(sha(P/name)==digest for name,digest in review['referenced_artifact_hashes'].items())
    print('Sealed', len(files), 'artifacts; export remains false.')


if __name__=='__main__':
    main()
