"""One action-independent anchored-bind trial; no generation or motion fitting."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.rig_quality import pose_sheet
from animagic.stages.motion_quality import sha256
from experiments.anchored_surface_bind import repair
from experiments.pose_weight_compression import truncate
from experiments.evaluate_salvage_skintokens import strain_metrics, dump
from experiments.evaluate_skintokens_seams import coincidence, patch_skin, compare_surface

BASE = Path('experiments/out/salvage_skintokens')
OUT = Path('experiments/out/salvage_dense_bind')
SURFACE = Path('experiments/out/salvage_skintokens_seams/surface.npz')


def main():
    OUT.mkdir(exist_ok=True)
    inputs = [BASE/n for n in ['prediction_raw.npz', 'evaluation_reference.npz', 'motion.npz', 'probes.npz', 'regions.npz']]
    inputs += [SURFACE, Path('experiments/anchored_surface_bind.py'), Path(__file__)]
    protocol = {'inputs': {str(p): sha256(p) for p in inputs},
        'stage': 'dense bind, after one prediction and before four-weight compression or transfer',
        'new_predictions': 0, 'gpu_jobs': 0, 'motion_path': 'frozen saved direct source run',
        'hypothesis': 'Confidence anchors preserve predicted rigid areas while a screened harmonic surface solve softens abrupt uncertain transitions.',
        'policy': {'confidence': .95, 'screening': .1},
        'budget': 'One solve, no parameter sweep. No motion/probes/regions enter repair.',
        'difference_from_rejected_goat_diffusion': 'Exact screened solve with hard confident anchors, applied to all authorized source surface groups. Still tests the same broad smoothness prior; the prior may fail again.',
        'decision': 'Reject promotion if any frozen region regresses in either peak or p95 strain on the run or independent challenge poses; passing this is only numeric candidate eligibility.'}
    path = OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise RuntimeError('Frozen protocol changed; preserve prior trial')
    dump(path, protocol)
    ref = load_rig(BASE/'evaluation_reference.npz')
    mapping = np.load(SURFACE)['render_to_surface']
    w, solve = repair(ref.verts_arm, ref.faces, ref.weights, mapping, **protocol['policy'])
    dump(OUT/'solve.json', solve)
    # Load challenge motion only after the action-independent solve.
    motion = np.load(BASE/'motion.npz'); probes = np.load(BASE/'probes.npz')
    regions = dict(np.load(BASE/'regions.npz'))
    groups = [np.flatnonzero(mapping == i) for i in np.flatnonzero(np.bincount(mapping) > 1)]
    results = {'protocol_sha256': sha256(path), 'solve': solve, 'variants': {}}
    for name, weights in [('raw_dense', ref.weights), ('raw_top4', truncate(ref.weights)),
                          ('anchored_dense', w), ('anchored_top4', truncate(w))]:
        folder = OUT/name; folder.mkdir(exist_ok=True)
        rig = replace(ref, weights=weights)
        v = motion_vertices(rig, motion['R'], motion['t'])
        pv = motion_vertices(rig, probes['R'], probes['t'])
        np.savez_compressed(folder/'evaluated.npz', verts=v, probe_verts=pv, fps=60.)
        data = dict(np.load(BASE/'evaluation_reference.npz')); data['weights'] = weights
        np.savez_compressed(folder/'rig_data.npz', **data)
        entry = {'run': strain_metrics(rig, v, regions), 'probes': strain_metrics(rig, pv, regions),
                 'seams_run': coincidence(weights, v, groups, rig.diag),
                 'seams_probes': coincidence(weights, pv, groups, rig.diag)}
        results['variants'][name] = entry
        if name.startswith('anchored'):
            control = results['variants']['raw_dense' if name.endswith('dense') else 'raw_top4']
            entry['regressions'] = [f'{stage}/{region}/{metric}'
                for stage in ['run', 'probes'] for region in regions
                for metric in ['peak_pct', 'p95_edge_peak_pct']
                if entry[stage][region][metric] > control[stage][region][metric]+1e-6]
            entry['numeric_candidate_eligible'] = not entry['regressions']
        ids = [0, 7, 14, 21, 28, 35]
        pose_sheet(rig, {'verts': v[ids], 'names': ['run '+str(i) for i in ids], 'front': np.array([0, -1, 0])}, folder/'run_sheet.png')
        ids = [0, 2, 4, 7, 9, 12, 14, 17, 19]
        pose_sheet(rig, {'verts': pv[ids], 'names': probes['names'][ids], 'front': np.array([0, -1, 0])}, folder/'probe_sheet.png')
        print(name, 'run', entry['run']['whole'], 'probe', entry['probes']['whole'], 'regressions', entry.get('regressions'), flush=True)
    exported = load_rig(BASE/'raw_transfer/rig_data.npz')
    rows = np.load(BASE/'raw_transfer/prediction_rows.npy')
    patch_skin(BASE/'raw_transfer.glb', OUT/'anchored_top4/rigged.glb', exported, truncate(w)[rows])
    results['surface_preservation'] = compare_surface(BASE/'raw_transfer.glb', OUT/'anchored_top4/rigged.glb')
    results.update(status='needs_review', default_promoted=False, visual_review='not_checked',
                   note='Rejected regional regressions preclude promotion regardless of aggregate gains. No new inference or GPU job.')
    dump(OUT/'evaluation.json', results)


if __name__ == '__main__':
    main()
