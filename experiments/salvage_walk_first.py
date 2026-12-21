"""Bounded walk-first source and reconstruction test on the saved Salvage rig."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import fal_client
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.config import Settings
from experiments.salvage_goofy_fall import sha, dump

OUT = ROOT / 'experiments/out/salvage_walk_first'
CHAR = ROOT / 'runs/salvage-conditioned-tumble'
IMAGE = CHAR / 'rig/turnaround/side_high_tracking.png'
ENDPOINT = 'google/gemini-omni-flash/v1.1/image-to-video'
PROMPT = (
    'Locked camera, full-body animation study of exactly the stocky deckhand in the reference. '
    'Keep the same slightly elevated side view, white studio, framing, character proportions '
    'and all multicolored textured tracking regions. The character faces the same direction throughout. '
    'He lowers his arms from the reference pose and performs a relaxed natural WALK IN PLACE, '
    'as if on a treadmill, staying centered. Show four clear alternating left-right walking steps '
    'at normal real-time speed, with short strides suitable for his short legs, small opposite arm swings, '
    'gentle weight transfer, heel-to-toe foot motion and at least one boot supporting him throughout. '
    'The swinging boot lifts clear of the floor. Keep both boots and both hands fully inside the frame. '
    'For the final half second he stops with both boots on the floor and rests upright. '
    'No running, hopping, crossing legs, turning toward camera, falling, floating, camera movement, '
    'zoom, cuts, extra limbs or changes to the tracking colors. Five seconds total.')


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = [Path(__file__), IMAGE, CHAR/'rig/rigged.glb', CHAR/'rig/rig_data.npz', CHAR/'rig/turnaround/cameras.json']
    data = dict(hypothesis='A simple walk localizes orientation, alternation and contact failures before a walk-to-fall source.',
        character='Salvage deckhand', path='video reconstruction diagnostic', playback='one-shot in-place walk then stop, 5s',
        budget='One fal walk source; source review before one unchanged MoCapAnything/geometric recovery. No regeneration sweep. Tumble deferred if walking fails.',
        rig='Existing conditioned SkinTokens rig, unchanged and still unqualified', endpoint=ENDPOINT,
        prompt=PROMPT, hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        evidence='Generated visible motion; source camera and identity require review. Tracking colors are appearance, not verified 3D joint labels.',
        priors='Fixed reference camera; inferred depth. In-place support needs a treadmill/belt model for contact-speed interpretation.',
        evaluation='Source foot alternation, orientation, framing and settling; then raw/decoded skeleton, actual mesh, per-foot contact and deformation. Compare unchanged reconstruction route to saved fall; no manual landmark repair.',
        promotion='Diagnostic only. No automatic rig/animation/default approval; no source-grounded world root travel claim.')
    p = OUT/'protocol.json'
    if p.exists():
        assert json.loads(p.read_text()) == data
    else:
        dump(p, data)


def generate():
    protocol = json.loads((OUT/'protocol.json').read_text())
    for p, h in protocol['hashes'].items():
        assert sha(ROOT/p) == h, p
    client = fal_client.SyncClient(key=Settings().fal_key)
    path = OUT/'request.json'
    if path.exists():
        data = json.loads(path.read_text())
        assert data.get('request_id'), 'Uncertain submission; retrieve ID before retrying'
        handle = client.get_handle(ENDPOINT, data['request_id'])
    else:
        url = client.upload_file(str(IMAGE))
        data = dict(endpoint=ENDPOINT, prompt=PROMPT, reference_sha256=sha(IMAGE), status='submitting')
        dump(path, data)
        handle = client.submit(ENDPOINT, arguments=dict(prompt=PROMPT, image_url=url, duration=5, aspect_ratio='16:9', resolution='720p'))
        data.update(request_id=handle.request_id, status='submitted')
        dump(path, data)
    print('Request', data['request_id'], flush=True)
    result_path = OUT/'video_result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else handle.get()
    dump(result_path, result)
    video = OUT/'reference.mp4'
    if not video.exists():
        with httpx.stream('GET', result['video']['url'], follow_redirects=True, timeout=600) as response:
            response.raise_for_status()
            with video.with_suffix('.partial').open('wb') as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)
        video.with_suffix('.partial').replace(video)
    data.update(status='completed', video_sha256=sha(video))
    dump(path, data)
    print('Saved', video, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=['prepare', 'generate'])
    globals()[parser.parse_args().stage]()
