"""Freeze one pose-generation overlap trial; no new video, anchor, or rig."""
from pathlib import Path
import hashlib
import json
import py_compile
import shutil
import tarfile

R = Path(__file__).resolve().parents[1]
B = R/'experiments/out/dog_actionmesh_turn_hop'
S = R/'experiments/out/dog_turn_hop_latent_shapes'
P = R/'experiments/out/dog_turn_hop_stage1_overlap'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    P.mkdir(exist_ok=False)
    shutil.copytree(B/'checkpoint', P/'checkpoint')
    shutil.copytree(B/'input', P/'input')
    shutil.copytree(B/'output', P/'baseline')
    (P/'source.mp4').symlink_to(B/'source.mp4')
    (P/'baseline-independent').symlink_to(S/'independent', target_is_directory=True)
    worker = R/'experiments/run_turn_hop_stage1_overlap_gpu.py'
    py_compile.compile(str(worker), doraise=True)
    shutil.copy2(worker, P/'worker.py')
    frozen = [B/'source.mp4', B/'raw-motion-review.json', B/'workflow-review.json',
              B/'checkpoint/motion-latents.pt', B/'checkpoint/anchor-native.npz',
              B/'output/deformations_vertices.npy', B/'output/deformations_faces.npy',
              S/'workflow-review.json', S/'measurements.json']
    frozen += sorted((B/'input').glob('*.png')) + sorted((S/'independent').glob('*.npz'))
    upstream = {str(p.relative_to(B/'upstream')): sha(p) for p in (B/'upstream').rglob('*') if p.is_file()}
    rr = json.loads((B/'run-record.json').read_text())
    protocol = dict(
        path='Same beagle turning hop; novel-motion video reconstruction',
        hypothesis='More already-generated Stage I context may stabilize shape generation across the hop handoff.',
        change='Stage I sliding_window_denoiser 15 -> 8. Stage II remains original hop stride 8.',
        stage1_windows=[list(range(0,16)), list(range(8,24)), list(range(15,31))],
        baseline_stage1_windows=[list(range(0,16)), list(range(15,31))],
        seed_policy='Original seed44 + window index; not a per-frame matched-noise ablation. Changing windows changes noise assignment and future image context as well as overlap.',
        fixed='Same31 RGBA input frames at6fps; same opening latent/mesh reused, model weights,30 steps,guidance, image processing, spatial decoder, StageII stride8. No smoothing or repair.',
        controls='Replay unchanged first StageI window; exact spatial opening reconstruction; complete frozen-latent StageII replay. Stop on mismatch.',
        control_latent_max_abs=1e-5, control_mesh_max_abs=1e-5,
        budget='One Stage I candidate (3windows),31 independent spatial readouts,baseline and candidate StageII. No sweep;2100s worker timeout.',
        representation='Raw constant-topology meshes and changing-topology diagnostic shapes, no skeleton or game export. Keep SkinTokens as eventual delivery rig.',
        review='All31 native poses in fixed opposite and quarter views beside original recovery and source. Inspect frame17 limbs, frames18-30 ribbons, early regressions and held-ending drift. Lower strain alone cannot approve missing motion.',
        measurement='Tracked meshes: fixed rest-edge strain tails, degenerate faces and held-end vertex motion. Independent meshes: connected surface components and area; compare surface sets, never shared vertex IDs. No ground-truth pose claim.',
        promotion='No shared default promotion without held-out known motion and saved-case regressions.',
        input_hashes={str(p.relative_to(P)): sha(p) for folder in ['input','checkpoint','baseline'] for p in (P/folder).rglob('*') if p.is_file()},
        upstream_hashes=upstream,
        latent_item_hashes=rr['checkpoint']['latent_item_hashes'],
        worker_sha256=sha(worker),
        frozen_inputs={str(p.relative_to(R)): sha(p) for p in frozen})
    (P/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    (P/'workflow-review.json').write_text(json.dumps(dict(status='prepared_not_run', user_acceptance=None,
        summary=dict(technical_status='not_run',status='needs_review',export=False),
        representation=protocol['representation'],baseline_rejection_preserved=True),indent=2)+'\n')
    with tarfile.open(P/'input.tar.gz','w:gz') as tar:
        for name in ['protocol.json','checkpoint','input','baseline','worker.py']:
            tar.add(P/name,arcname=name)
    print('Prepared one Stage I overlap candidate; originals frozen.')


if __name__ == '__main__':
    main()
