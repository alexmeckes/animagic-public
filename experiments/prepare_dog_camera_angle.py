"""Freeze identical known turning-jump geometry for a two-camera experiment."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

R = Path(__file__).resolve().parents[1]
P = R/'experiments/out/dog_camera_angle'
S = R/'experiments/out/dog_actionmesh_turn_hop'
J = R/'experiments/out/dog_actionmesh_hurdle_landing_rig/delivery/evaluated.npz'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    P.mkdir(exist_ok=False)
    mesh, jump = np.load(S/'original-mesh.npz'), np.load(J)
    rest = mesh['vertices'].astype(float)
    distance, ix = cKDTree(jump['vertices'][0]).query(rest)
    assert distance.max()<1e-5 and jump['vertices'].shape[0]==31 and float(jump['fps'])==6
    v = jump['vertices'][:, ix].astype(float)
    v += rest-v[0]
    times = np.arange(31)/6
    phase = np.clip((times-2.4)/1.1, 0, 1)
    yaw = np.deg2rad(150)*phase**2*(3-2*phase)
    pivot = np.load(R/'experiments/out/dog_actionmesh_rotation_control/truth.npz')['pivot']
    rotations = Rotation.from_euler('z', yaw[:,None]).as_matrix()
    truth = np.einsum('fij,fvj->fvi', rotations, v-pivot)+pivot
    assert np.max(abs(truth[0]-rest))<1e-12
    np.savez_compressed(P/'truth.npz', vertices=truth, unturned=v, faces=mesh['faces'], rest=rest,
                        seconds=times, yaw=yaw, rotations=rotations, pivot=pivot)
    edges = np.unique(np.sort(np.concatenate([mesh['faces'][:,[0,1]],mesh['faces'][:,[1,2]],mesh['faces'][:,[2,0]]]),1),axis=0)
    lengths = lambda a:np.linalg.norm(a[:,edges[:,0]]-a[:,edges[:,1]],axis=-1)
    assert np.max(abs(lengths(truth)-lengths(v)))<1e-12
    for name in ['side','quarter']:
        (P/name).mkdir()
    frozen = [J,S/'original-mesh.npz',S/'original-generated.glb',S/'model-preflight.json',
              R/'experiments/out/dog_actionmesh_hurdle_landing_rig/workflow-review.json']
    pr = dict(date='2026-09-19',path='Known-render camera diagnostic supporting the active beagle turning-hop video-recovery task; SkinTokens retained for eventual delivery.',
        hypothesis='A fixed elevated three-quarter input view may improve motion/shape recovery compared with a side input view on identical known turning-jump geometry.',
        source='Saved selected SkinTokens hurdle-jump evaluation,31poses at6fps, remapped to original textured mesh; add the exact same150degree root turn in both cases. Existing input deformation limits retained. This is not the exact failed AI-video hop.',
        frames=31,fps=6,seed=44,cases=['side','quarter'],
        cameras=dict(side=[1,0,.18],quarter=[1,-.7,.35]),
        fixed='Same vertices, materials, frame times, orthographic scale, world lighting, alpha policy, shared preprocessing crop, seed and weights. StageI stride15; StageII stride8. Two independent view-specific Stage0 anchors, no hard-pose insertion.',
        intervention='Camera azimuth and elevation together: a practical view change, not separation of azimuth from elevation. View-specific generated anchor differences are part of the end-to-end effect.',
        preprocessing='Exact render alpha, no per-frame centering or rescaling. Upstream native preprocessing shared across all62frames. Preserve full silhouette; no ground-truth geometry/camera supplied to inference.',
        evaluation='One initial similarity registration percase, initialized by known camera orientation difference; fixed afterward. Centered surface-set distances remove translation only. Compare heading, local distortion, truth strain and frame-to-frame motion separately; a stable mesh that ignores the turn fails.',
        decision='Descriptive paired comparison plus agent review of all native poses from opposing output views. No universal quality threshold or default promotion. If either opening registration p95 exceeds10%height, withhold absolute pose comparisons for that case.',
        budget='One GPU session;2Stage0 anchors,2full StageI sequences,2StageII decodes;2100seconds worker cap; no sweeps.',
        limits=['One deterministic seed, one constructed motion and one character do not establish AI-video robustness.',
                'Known rendered alpha bypasses segmentation; existing skeletal input is not contact/anatomically qualified.',
                'No new rig fit, skin changes, source AI generation, TypeSafe API call or game export.'],
        frozen_inputs={str(p.relative_to(R)):sha(p) for p in frozen},truth_sha256=sha(P/'truth.npz'),
        pipeline_sha256='0934b6801676a9e6f188e5b07450109e0c3359c10fa1230a9b9c69f056fd50f2')
    (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
    (P/'workflow-review.json').write_text(json.dumps(dict(summary=dict(technical_status='prepared',status='needs_review',export=False),user_acceptance=None,prior_rejections_preserved=True),indent=2)+'\n')
    print('Prepared one known turning jump for two camera views; truth stays local.')


if __name__=='__main__':
    main()
