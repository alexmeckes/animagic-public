"""Local, frozen-cache regression check for the production quality gate.

No generation, tracking, or solver sweeps. Cached mesh diagnostics are explicitly
separate from actual export roundtrip evidence.
"""
from dataclasses import asdict
import json
from pathlib import Path

from animagic import vcache
from animagic.rig import load_rig
from animagic.stages.motion_quality import QualityPolicy, evaluate_mesh, load_baseline, sha256


def main():
    root = Path('experiments/out/sole_support_guarded')
    out = Path('experiments/out/motion_quality_workflow')
    out.mkdir(parents=True, exist_ok=True)
    results = {'policy': asdict(QualityPolicy()), 'evidence': 'cached mesh diagnostics, not new exports', 'cases': {}}
    for name in ('jump', 'walk_stop', 'walk', 'run', 'biped', 'exact_walk'):
        source = root/name
        data = json.loads((source/'results.json').read_text())
        rig_path = Path('runs')/data['rig']/'rig'/'rig_data.npz'
        rig = load_rig(rig_path)
        report = evaluate_mesh(rig, vcache.load(source/'bake.npz'),
                               playback='one-shot' if name in ('jump', 'walk_stop') else 'loop',
                               baseline=load_baseline(rig, data['baseline']))
        report['input_sha256'] = {str(p): sha256(p) for p in [rig_path, source/'bake.npz', Path(data['baseline'])]}
        (out/f'{name}.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        results['cases'][name] = {'status': report['status'], 'paws': len(report['paws']),
                                 'failed_checks': report['failed_checks'],
                                 'floor_penetration_pct_diag': report['checks']['ground_penetration']['peak']}
    (out/'regressions.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    # These saved candidates still have known physical/fidelity failures; none
    # may silently enter approved exports merely because a file was written.
    assert all(case['status'] == 'needs_review' for case in results['cases'].values())


if __name__ == '__main__':
    main()
