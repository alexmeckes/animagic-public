"""Bind the explicit visual review to validated artifacts; never infer acceptance."""
from pathlib import Path
import hashlib
import json

R=Path(__file__).resolve().parents[1]
P=R/'experiments/out/dog_turn_hop_stage1_overlap'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    validation=json.loads((P/'validation.json').read_text())
    visual=json.loads((P/'visual-review.json').read_text())
    assert validation['status']=='passed'
    assert visual['status'] in ['rejected','needs_review','accepted_for_further_diagnosis']
    assert visual['user_acceptance'] is None
    for name,h in visual['reviewed_artifact_hashes'].items():
        assert sha(P/name)==h, ('stale visual review',name)
    files=[p for p in P.rglob('*') if p.is_file() and not p.is_symlink()
           and p.suffix in ['.json','.npz','.npy','.pt','.png','.jpg','.mp4','.gif','.yaml','.py']
           and p.name not in ['workflow-review.json','progress.json']]
    record=dict(reviewer='Codex agent', user_acceptance=None,
        summary=dict(technical_status='passed',status=visual['status'],export=False),
        path='Novel-motion video reconstruction; Stage I window-policy ablation',
        representation='Raw unrigged tracked meshes and independent changing-topology surfaces',
        baseline_rejection_preserved=True,visual_review=visual,
        rig='Existing SkinTokens skeleton unchanged; no new rig or transfer',
        services='One cached RunPod ActionMesh job; no new video, Stage0 anchor generation or SkinTokens inference',
        artifact_hashes={str(p.relative_to(P)):sha(p) for p in files},
        implementation_hashes={str(p.relative_to(R)):sha(p) for p in (R/'experiments').glob('*turn_hop_stage1_overlap*.py')},
        unchecked=['Source-calibrated 3D pose','Physical contacts','Skin deformation','Skeletal export','Engine playback','Generalization'],
        default_promotion=False)
    (P/'workflow-review.json').write_text(json.dumps(record,indent=2)+'\n')
    assert all(sha(P/n)==h for n,h in record['artifact_hashes'].items())
    print('Sealed',len(record['artifact_hashes']),'artifact hashes; export remains false.')


if __name__=='__main__':
    main()
