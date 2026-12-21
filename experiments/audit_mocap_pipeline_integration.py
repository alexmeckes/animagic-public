"""Saved-output parity audit; no inference or changes to motion/skin."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.mocap import hashes, write_json

OUT = ROOT/'experiments/out/mocap_pipeline_integration'
CONCEPT = ROOT/'runs/salvage-conditioned-tumble/concepts/natural-fall-pipeline-integration--side--mocapanything--one-shot'


def main():
    manifest = json.loads((CONCEPT/'manifest.json').read_text())
    stages = {k: v['outputs'] for k, v in manifest['stages'].items() if v['status'] == 'done'}
    current = np.load(stages['predict']['raw_prediction'])
    baseline = np.load(ROOT/'experiments/out/salvage_mocapanything_upstream_controls/candidate/raw_prediction.npz')
    motion = np.load(stages['decode']['motion'])
    prototype = np.load(ROOT/'experiments/out/salvage_geometric_decoder/fall.npz')
    before = np.load(stages['skeletal']['bake_npz'])
    after = np.load(CONCEPT/'quality/glb_reimport.npz')
    corner_error = np.linalg.norm(before['verts'][:, before['faces']]-after['verts'][:, after['faces']], axis=-1)
    summary = json.loads((CONCEPT/'summary.json').read_text())
    parity = dict(raw_position_max_delta=float(abs(current['position']-baseline['position']).max()),
        raw_rotation6d_max_delta=float(abs(current['rot6d']-baseline['rot6d']).max()),
        prototype_position_max_delta=float(abs(motion['position']-prototype['prototype_position']).max()),
        prototype_rotation_max_delta=float(abs(motion['R']-prototype['prototype_R']).max()),
        posed_mesh_corner_roundtrip_max=float(corner_error.max()),
        pre_export_vertices=before['verts'].shape[1], reimport_vertices=after['verts'].shape[1],
        frames=len(motion['position']), fps=float(motion['fps']))
    assert parity['raw_position_max_delta'] == parity['raw_rotation6d_max_delta'] == 0
    assert parity['prototype_position_max_delta'] < 1e-12 and parity['prototype_rotation_max_delta'] < 1e-12
    assert parity['posed_mesh_corner_roundtrip_max'] < 1e-5
    assert parity['frames'] == 64 and parity['fps'] == 12.8
    assert not summary['export'] and summary['status'] in ('needs_review', 'rejected')
    previews = {}
    for key, path in [('mesh', stages['skeletal']['preview']), ('skeleton', stages['decode']['skeleton_preview'])]:
        data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
            '-show_entries', 'stream=r_frame_rate,duration,nb_read_frames', '-of', 'json', path]))['streams'][0]
        assert int(data['nb_read_frames']) == 64 and abs(float(data['duration'])-5) < .01
        previews[key] = data
    write_json(OUT/'validation.json', dict(integration_status='passed', animation_status=summary['status'],
        technical_motion_status=summary['technical_status'], parity=parity, previews=previews,
        execution={k: stages['predict'][k] for k in ('device', 'precision', 'inference_seconds')},
        scope='One local MPS inference; same saved SkinTokens rig. No new rigging or remote GPU.',
        hashes=hashes([CONCEPT/'manifest.json', CONCEPT/'summary.json', CONCEPT/'workflow.json',
            stages['predict']['raw_prediction'], stages['decode']['motion'], stages['skeletal']['out'],
            stages['skeletal']['bake_npz'], CONCEPT/'quality/glb_reimport.npz', CONCEPT/'quality/report.json',
            stages['decode']['skeleton_phases'], OUT/'mesh_frame.png'])))
    print(json.dumps(parity, indent=2))


if __name__ == '__main__':
    main()
