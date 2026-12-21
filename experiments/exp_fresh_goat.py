"""One fresh Hunyuan goat and one hard action under a frozen production policy.

Run generate, prepare, then concept. Requests and completed stages resume without
quality-based resubmission. The existing GPU pod is stopped after each GPU stage.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import fal_client
import httpx

from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.pipeline import prepare_character, run_concept

NAME = 'goat_fresh'
OUT = Path('experiments/out/fresh_goat')
ASSETS = Path('assets/gen/goat_fresh')
ASSET = ASSETS/'goat.glb'
ENDPOINT = 'fal-ai/hunyuan3d-v3/text-to-3d'
MODEL_PROMPT = ('A stylized low-poly mountain goat with an ivory body, tan face, charcoal hooves and two small '
                'backward-curving horns. Full body standing evenly on four clearly separate legs in a neutral pose. '
                'Simple geometric shapes and flat painted colors. A single standalone 3D game character.')
CONCEPT = ('The mountain goat begins standing on all four hooves. It shifts its weight onto its hind legs '
    'and rears up, lifting both front hooves clear of the ground and bending its front knees. '
    'It balances briefly on its two hind hooves, then lowers its front hooves gently back to the ground. '
    'Once on all four hooves, it makes a deliberate quarter-turn to its left using short coordinated steps, '
    'then stands still in its new orientation. One rear-up only, no jump and no second rear. '
    'Keep the entire body, horns and all four hooves inside the frame. '
    'Complete the rear-up by four seconds and the turn by six seconds, then hold a balanced still pose '
    'for the final two seconds, including the head and tail.')


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False)+'\n')


def settings():
    return Settings(backend='runpod', video_provider='omni', motion_source='track', clip_seconds=8,
                    max_verts=5000, ik_iters=300, two_pass=True, cleanup='lock', reshoot=False,
                    motion_prior='none', contact_weight=0., runpod_auto_start=False, runpod_auto_stop=False)


def protocol(s):
    frozen = {'character': NAME, 'model_endpoint': ENDPOINT,
              'model_arguments': {'prompt': MODEL_PROMPT, 'face_count': 40000, 'generate_type': 'Normal', 'enable_pbr': False},
              'concept': CONCEPT, 'playback': 'one-shot', 'view': 'side_high', 'seed': 0,
              'source_hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('animagic').rglob('*.py'))},
              'settings': s.model_dump(mode='json', exclude={'fal_key','minimax_api_key','runpod_api_key','hf_token'}),
              'attempt_policy': 'One successful new model and one new video; first model request was rejected before output, then shortened. No quality-based regeneration or per-clip solver tuning.',
              'review_criteria': ['four distinct limbs and an unrigged original model',
                  'hind-hoof support during rearing; front hooves visibly airborne',
                  'front-hoof return followed by a quarter-turn using coordinated steps',
                  'same event order and plausible silhouette from source, opposite, and front cameras',
                  'final two seconds settled; exported mesh passes the shared one-second ending gate',
                  'final export inspected even if the router selects vertex cache'],
              'ground_truth': False}
    path = OUT/'protocol.json'
    if path.exists():
        old = json.loads(path.read_text())
        for key, value in frozen.items():
            if old[key] != value:
                raise RuntimeError(f'Frozen protocol changed: {key}')
    else:
        dump(path, {**frozen, 'created_unix': time.time(),
                    'git_commit': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()})
    return frozen


def generate(s, frozen):
    if ASSET.exists():
        print('Generated model already saved; reusing original request.', flush=True)
        return
    client = fal_client.SyncClient(key=s.fal_key)
    request_path = ASSETS/'request.json'
    if request_path.exists():
        request = json.loads(request_path.read_text())
        if not request.get('request_id'):
            raise RuntimeError('Previous submission outcome uncertain; recover its request ID before resuming.')
        handle = client.get_handle(ENDPOINT, request['request_id'])
    else:
        request = {'endpoint': ENDPOINT, 'arguments': frozen['model_arguments'], 'status': 'submitting'}
        dump(request_path, request)
        handle = client.submit(ENDPOINT, arguments=request['arguments'])
        request.update(request_id=handle.request_id, status='submitted')
        dump(request_path, request)
    print('Model request', request['request_id'], flush=True)
    result_path = ASSETS/'result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else handle.get()
    dump(result_path, result)
    with httpx.stream('GET', result['model_glb']['url'], follow_redirects=True, timeout=300) as response:
        response.raise_for_status()
        tmp = ASSET.with_suffix('.partial')
        with tmp.open('wb') as f:
            for chunk in response.iter_bytes():
                f.write(chunk)
        tmp.replace(ASSET)
    dump(ASSETS/'provenance.json', {'request_id': request['request_id'], 'sha256': hashlib.sha256(ASSET.read_bytes()).hexdigest(),
                                 'bytes': ASSET.stat().st_size})
    print('Saved fresh model', ASSET, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['generate','prepare','concept'])
    args = parser.parse_args()
    s = settings()
    frozen = protocol(s)
    if args.stage == 'generate':
        generate(s, frozen)
        return
    if args.stage == 'concept' and (OUT/'concept.json').exists():
        print('Completed first run exists; use check-motion for reinspection, not regeneration.', flush=True)
        return
    if not ASSET.exists():
        raise RuntimeError('Run generate first')
    backend = RunPodBackend(s)
    if backend.find_pod() is None:
        raise RuntimeError('Existing configured GPU pod not found')
    started = time.monotonic()
    try:
        backend.up(wait_setup=False)
        if args.stage == 'prepare':
            result = prepare_character(s, NAME, ASSET, backend=backend, front='auto')
        else:
            result = run_concept(s, NAME, CONCEPT, backend=backend, view='side_high', seed=0, playback='one-shot')
        dump(OUT/f'{args.stage}.json', result)
        dump(OUT/f'{args.stage}_timing.json', {'seconds': time.monotonic()-started})
        print('Completed', args.stage, result.get('status', 'done'), flush=True)
    except BaseException as exc:
        dump(OUT/f'{args.stage}_failure.json', {'type': type(exc).__name__, 'message': str(exc),
                                            'seconds': time.monotonic()-started})
        raise
    finally:
        backend.stop()
        pod = backend.find_pod()
        status = pod.get('desiredStatus') if pod else None
        dump(OUT/f'{args.stage}_pod_final.json', {'status': status})
        print('GPU final status', status, flush=True)


if __name__ == '__main__':
    main()
