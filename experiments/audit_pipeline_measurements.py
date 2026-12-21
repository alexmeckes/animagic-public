"""Replay immutable saved cases through the shared production measurement gates."""
from pathlib import Path
import sys
import json
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic import vcache
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.measurements import check_measurements, digest
OUT = ROOT/'experiments/out/pipeline_measurement_gates'
RIG = ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz'
CAM = ROOT/'runs/salvage-conditioned-tumble/rig/turnaround/cameras.json'


def pin(p):
    return dict(path=str(Path(p).resolve()), sha256=digest(p))


def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/'regressions.json').exists(), 'Preserve completed regression evidence'
    rig = load_rig(RIG)
    reg = np.load(ROOT/'experiments/out/salvage_walk_arm_intersection/regions.npz')
    regions = dict(near_arm=reg['near_faces'].tolist(), far_arm=reg['far_faces'].tolist(), body=reg['body_faces'].tolist())
    dom = rig.weights.argmax(1)
    for name, bone in [('near_hand', 15), ('far_hand', 21)]:
        regions[name] = np.flatnonzero((dom[rig.faces] == bone).sum(1) >= 2).tolist()
    coeff = rig.weights[:, :, None]*(rig.verts_arm[:, None]-rig.heads[None])
    reports = {}
    for sequence, names in [('salvage_arm_local_contact', ['truth', 'old_correct', 'perturbed_start']),
                            ('salvage_walk_local_contact', ['baseline', 'rejected'])]:
        parent = ROOT/'experiments/out'/sequence
        motion = np.load(parent/'dense-motion.npz')
        synthetic = sequence == 'salvage_arm_local_contact'
        source = parent/'truth-masks.npz' if synthetic else ROOT/'experiments/out/salvage_walk_first/reference.mp4'
        obs_path = parent/'observations.json' if synthetic else ROOT/'experiments/out/salvage_walk_arm_clearance/observations.json'
        obs = json.loads(obs_path.read_text())
        baseline = None
        for name in names:
            folder = OUT/f'{sequence}-{name}'; folder.mkdir(exist_ok=True)
            G, P = motion[name+'_R'], motion[name+'_P']
            vertices = np.stack([np.einsum('jab,njb->na', g, coeff)+rig.weights@p for g, p in zip(G, P)])
            cache = folder/'dense.npz'
            vcache.save(cache, vertices, rig.faces, fps=51.2, up='z')
            profile = dict(version=1, rig_sha256=digest(RIG), frames=64, fps=12.8, substeps=4,
                regions=regions, collision_pairs=[['near_arm', 'body'], ['far_arm', 'body']],
                region_provenance='Frozen complete-triangle regions from the saved intersection audit; includes mixed boundary vertices.',
                source=pin(source), camera=pin(CAM), camera_view='side_high',
                observation_provenance=f'Saved observations {pin(obs_path)}; exact rendered centroids for synthetic, checked image regions for walk.',
                assumptions=['Declared arm/body pairs only; no volume containment.',
                             'Far hand has no observations in synthetic control; never evaluated as an image pass.',
                             'Camera and source identity assumed as in frozen experiment.'],
                observations=[dict(seconds=o['frame']/12.8, region=['near_hand','far_hand'][o['side']],
                    uv=o['uv'], split=o['split'], radius_px=2 if synthetic else 20) for o in obs])
            if baseline:
                profile['baseline'] = pin(baseline)
            pp = folder/'profile.json'; save(pp, profile)
            report = check_measurements(Settings(), RIG, rig, cache, pp, folder/'measurements',
                                        frames=64, fps=12.8, correspondence=True)
            reports[f'{sequence}/{name}'] = dict(status=report['status'], checks=report['checks'])
            print(f'{sequence}/{name}', json.dumps(reports[f'{sequence}/{name}']), flush=True)
            if baseline is None:
                baseline = cache
    assert reports['salvage_arm_local_contact/truth']['status'] == 'passed'
    assert not reports['salvage_arm_local_contact/old_correct']['checks']['surface_intersections']['passed']
    assert reports['salvage_arm_local_contact/perturbed_start']['checks']['surface_intersections']['passed']
    for name in ('baseline', 'rejected'):
        checks = reports[f'salvage_walk_local_contact/{name}']['checks']
        assert not checks['surface_intersections']['passed']
        assert not checks['source_surface_visibility']['passed']
    save(OUT/'regressions.json', dict(status='passed', scope='Shared measurement gate regressions, not motion qualification', cases=reports,
        code=pin(__file__)))


if __name__ == '__main__':
    main()
