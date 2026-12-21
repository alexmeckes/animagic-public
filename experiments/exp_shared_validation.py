"""Run the production-aligned evaluator on cached fox clips and a local animated biped."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.validate import validate
from local_tracker import LocalTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('character', choices=['fox', 'pear'])
    parser.add_argument('--tag', default='shared')
    args = parser.parse_args()
    out = Path('experiments/out/shared_validation')
    out.mkdir(parents=True, exist_ok=True)
    settings = Settings(max_verts=12000, backend='mock')
    backend = LocalTracker()
    actions = ['Walk', 'Run'] if args.character == 'fox' else ['preset:biped:walk.001']
    for action in actions:
        result = validate(settings, args.character, action, view='side_high', texture='tracking',
                          seconds=4, tag=args.tag, backend=backend)
        dest = out/f'{args.character}_{action.replace(":", "_")}_{args.tag}.json'
        dest.write_text(json.dumps(result, indent=2))
        print(dest, flush=True)


if __name__ == '__main__':
    main()
