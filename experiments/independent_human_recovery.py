"""Bounded SAM 3D Body observation trial, with resumable paid requests.

This is independent single-image human pose inference, not video motion recovery.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'experiments/out/independent_human_recovery'
ENDPOINT = 'fal-ai/sam-3/3d-body'


def save(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    assert not (OUT / 'protocol.json').exists()
    sources = {
        'fall': ROOT / 'experiments/out/salvage_goofy_fall/reference.mp4',
        'control': ROOT / 'experiments/out/salvage_run_control/reference/source_run.mp4',
    }
    cases = [('control_000', 'control', 0), ('fall_000', 'fall', 0), ('fall_053', 'fall', 53)]
    for name, source, frame in cases:
        d = OUT / name
        d.mkdir(exist_ok=True)
        cap = cv2.VideoCapture(str(sources[source]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, im = cap.read()
        assert ok, name
        cv2.imwrite(str(d / 'input.png'), im)
        save(d / 'input.json', dict(source=str(sources[source].relative_to(ROOT)), source_sha256=sha(sources[source]), frame=frame, fps=cap.get(cv2.CAP_PROP_FPS), input_sha256=sha(d / 'input.png')))
        cap.release()
    save(OUT / 'protocol.json', dict(
        path='Novel-motion video reconstruction: independent single-image human pose preflight',
        hypothesis='A human-specific estimator recovers upright opening and articulated landing from the unchanged stylized video without the target rig.',
        endpoint=ENDPOINT, cases=[c[0] for c in cases],
        budget='Three initial requests. At most 25 additional unique fall frames if probes are useful; no automatic retries or parameter sweep. Quoted $0.02/unit, billing units not verified.',
        baseline='Unchanged source images; previous target-conditioned fall remains rejected.',
        evaluation='Inspect source, overlay and orthogonal body geometry for posture, limb identity, orientation and landing. Require single-person finite output. Sequence evaluation only if probes support it.',
        stop='Do not transfer failed human poses to the character. Per-image success cannot qualify temporal consistency, world trajectory or contact.',
        services='fal SAM 3D Body; no SkinTokens, target rig, MoCapAnything, RunPod or new video generation.',
        sources={str(p.relative_to(ROOT)):sha(p) for p in sources.values()},
        script_sha256=sha(Path(__file__)),
    ))
    save(OUT / 'backend-preflight.json', dict(gvhmr=dict(demo='https://littlefrog-gvhmr.hf.space', observed_http_status=502, attempts=2, inference_ran=False, local_blocker='No registered SMPL/SMPL-X body model assets found locally'), fallback='SAM 3D Body is per-image recovery, not GVHMR or temporal/world motion recovery.'))


def run(cases):
    import fal_client
    from animagic.config import Settings
    client = fal_client.SyncClient(key=Settings().fal_key)
    protocol = json.loads((OUT / 'protocol.json').read_text())
    for source, digest in protocol['sources'].items():
        assert sha(ROOT / source) == digest
    for name in cases:
        d = OUT / name
        inp = json.loads((d / 'input.json').read_text())
        assert sha(d / 'input.png') == inp['input_sha256']
        if (d / 'result.json').exists():
            continue
        if not (d / 'request.json').exists():
            assert not (d / 'submission_started.json').exists(), 'Ambiguous submission: recover request ID instead of resubmitting'
            args = dict(image_url=client.upload_file(str(d / 'input.png')), export_meshes=True, include_3d_keypoints=True, include_mhr_params=True)
            if (d / 'mask.png').exists():
                assert sha(d / 'mask.png') == inp['mask_sha256']
                args['mask_url'] = client.upload_file(str(d / 'mask.png'))
            save(d / 'arguments.json', args)
            save(d / 'submission_started.json', dict(time=time.time(), endpoint=ENDPOINT))
            h = client.submit(ENDPOINT, arguments=args)
            save(d / 'request.json', dict(request_id=h.request_id, endpoint=ENDPOINT, time=time.time()))
            print(name, 'submitted', h.request_id, flush=True)
    for name in cases:
        d = OUT / name
        req = json.loads((d / 'request.json').read_text())
        if not (d / 'result.json').exists():
            status = client.status(ENDPOINT, req['request_id'], with_logs=False)
            save(d / 'status.json', dict(status=type(status).__name__, time=time.time()))
            print(name, type(status).__name__, flush=True)
            if type(status).__name__ != 'Completed':
                continue
            try:
                result = client.result(ENDPOINT, req['request_id'])
            except Exception as e:
                save(d / 'error.json', dict(type=type(e).__name__, message=str(e)))
                print(name, 'provider error recorded', flush=True)
                continue
            save(d / 'result.json', result)
        result = json.loads((d / 'result.json').read_text())
        # Geometry is downloaded for numerical inspection, not a media-display workaround.
        # Provider visualization stays at its native returned URL.
        file = result.get('model_glb')
        if file and not (d / 'model.glb').exists():
            url = file if isinstance(file, str) else file['url']
            r = httpx.get(url, follow_redirects=True, timeout=120)
            r.raise_for_status()
            (d / 'model.glb').write_bytes(r.content)
        print(name, 'people', result.get('metadata', {}).get('num_people'), 'visualization', result.get('visualization'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'run'])
    p.add_argument('cases', nargs='*')
    a = p.parse_args()
    if a.stage == 'prepare':
        prepare()
    else:
        run(a.cases or ['control_000', 'fall_000', 'fall_053'])
