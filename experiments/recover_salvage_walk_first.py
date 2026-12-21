"""Run the unchanged integrated route once after hash-bound source review."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.config import Settings
from animagic.mocap_pipeline import run_mocap_concept
from experiments.salvage_walk_first import OUT, CHAR
from experiments.salvage_goofy_fall import sha, dump


def main():
    source = OUT/'reference.mp4'
    review = json.loads((OUT/'source-review.json').read_text())
    assert review['video_sha256'] == sha(source) and review['proceed_to_diagnostic_recovery']
    protocol = json.loads((OUT/'protocol.json').read_text())
    for p, digest in protocol['hashes'].items():
        assert sha(ROOT/p) == digest, p
    settings = Settings(motion_source='mocapanything', mocap_config=OUT/'mocap-config.json',
        allow_unqualified_rig=True, preview=True, preview_size=640, max_verts=100000,
        character_profile=ROOT/'profiles/salvage-humanoid-qualification.json')
    paths = [Path(__file__), OUT/'mocap-config.json', OUT/'source-review.json',
        ROOT/'animagic/mocap.py', ROOT/'animagic/mocap_pipeline.py', ROOT/'animagic/pose_decode.py',
        ROOT/'animagic/remote/mocapanything_worker.py']
    p = OUT/'recovery-protocol.json'
    data = dict(hashes={str(x.relative_to(ROOT)):sha(x) for x in paths},
        hypothesis='Unchanged learned inference and geometric decoding on a simpler source; no regional fitting or motion cleanup.',
        budget='One prediction; hash-verified resume for non-inference failures only. Per-worker timeout 900 seconds.',
        differences_from_fall='New walk source; integrated RMBG foreground instead of supplied pre-matted fall. Same paired reference/cameras, 64 samples, MPS float32, geometric decoder.',
        contacts='In-place belt velocity is unknown. Floor height and contact intervals inferred; do not claim world foot locking.')
    if p.exists():
        assert json.loads(p.read_text()) == data
    else:
        dump(p, data)
    start = time.monotonic()
    try:
        result = run_mocap_concept(settings, CHAR.name, 'walk first diagnostic',
            source_video=source, view='side', playback='one-shot', seed=20260912)
        dump(OUT/'result.json', result)
        print('Completed:', result['status'], 'directory:', result['dir'], flush=True)
    finally:
        dump(OUT/'execution.json', dict(elapsed_seconds=time.monotonic()-start,
            services='One fal video; local MPS inference and Blender; saved SkinTokens rig reused, no remote pod'))


if __name__ == '__main__':
    main()
