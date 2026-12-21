"""Bind the explicit diagnostic review to current artifacts and frozen sources."""
from pathlib import Path
import hashlib
import json

R=Path(__file__).resolve().parents[1]
P=R/'experiments/out/dog_turn_hop_direct_shapes'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert json.loads((P/'validation.json').read_text())['status']=='passed'
    visual=json.loads((P/'visual-review.json').read_text())
    assert visual['status'] in ['rejected','needs_review','accepted_for_further_diagnosis']
    assert visual['user_acceptance'] is None
    for n,h in visual['reviewed_artifact_hashes'].items():
        assert sha(P/n)==h,('stale visual evidence',n)
    files=[p for p in P.rglob('*') if p.is_file() and not p.is_symlink()
           and p.suffix in ['.json','.npz','.pt','.png','.jpg','.py']
           and p.name not in ['workflow-review.json','progress.json']]
    review=dict(summary=dict(technical_status='passed',status=visual['status'],export=False),
        reviewer='Codex agent',user_acceptance=None,baseline_rejection_preserved=True,
        representation='Five independent static raw mesh reconstructions; no temporal correspondence, skeleton, skin or animation.',
        services='One RunPod cached TripoSG/ActionMesh Stage0 session; no new source video, StageI, StageII, SkinTokens or rig fitting.',
        visual_review=visual,default_promotion=False,
        artifact_hashes={str(p.relative_to(P)):sha(p) for p in files},
        implementation_hashes={str(p.relative_to(R)):sha(p) for p in (R/'experiments').glob('*turn_hop_direct_shapes*.py')})
    (P/'workflow-review.json').write_text(json.dumps(review,indent=2)+'\n')
    assert all(sha(P/n)==h for n,h in review['artifact_hashes'].items())
    print('Sealed',len(review['artifact_hashes']),'artifacts; export remains false.')


if __name__=='__main__':
    main()
