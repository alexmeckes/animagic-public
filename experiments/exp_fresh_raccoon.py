"""Run the real pipeline on the freshly generated, initially unrigged Hunyuan raccoon.

Run from the repo root. Requires the local generated asset and configured fal/RunPod
credentials. Cached stages resume normally; this script never uses mock providers.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.pipeline import prepare_character, run_concept


NAME = 'raccoon_fresh'
ASSET = Path('assets/gen/raccoon_fresh/raccoon.glb')
CONCEPT = ('The raccoon walks forward at a relaxed pace on all four paws for five seconds, '
           'then comes to a complete stop and turns its head to look around curiously. '
           'Its ringed tail sways gently. Natural coordinated quadruped steps.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'concept'])
    parser.add_argument('--front', default='auto')
    args = parser.parse_args()
    settings = Settings(backend='runpod', video_provider='omni', max_verts=5000,
                        clip_seconds=8, runpod_auto_stop=False)
    backend = RunPodBackend(settings)
    out = Path('experiments/out/fresh_raccoon')
    out.mkdir(parents=True, exist_ok=True)
    public_settings = settings.model_dump(mode='json', exclude={
        'fal_key', 'minimax_api_key', 'runpod_api_key', 'hf_token'})
    (out/'settings.json').write_text(json.dumps(public_settings, indent=2))
    if args.stage == 'prepare':
        try:
            result = prepare_character(settings, NAME, ASSET, backend=backend, front=args.front)
        except BaseException:
            backend.stop()
            raise
    else:
        try:
            result = run_concept(settings, NAME, CONCEPT, backend=backend)
        finally:
            backend.stop()
    (out/f'{args.stage}.json').write_text(json.dumps(result, indent=2, default=str))
    print(out/f'{args.stage}.json', flush=True)


if __name__ == '__main__':
    main()
