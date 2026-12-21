"""Run one paired SkinTokens experiment on the existing pod; always stop it."""
import json
import argparse
import shlex
from pathlib import Path
import time

import httpx

from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.stages.motion_quality import sha256

OUT = Path('experiments/out/skintokens_ablation')
REMOTE = '/workspace/animagic/skintokens_goat_ablation'


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2)+'\n')


def main(source=Path('runs/goat-fresh/source_decimated.glb'), out=OUT, remote=REMOTE, seed=20260910):
    OUT, REMOTE = Path(out), remote
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'complete.json').exists():
        saved = json.loads((OUT/'protocol.json').read_text())
        if saved['source_sha256'] != sha256(source) or saved['seed'] != seed:
            raise RuntimeError('Completed output belongs to a different input or seed; choose a new experiment directory')
        print('Paired experiment already downloaded; reuse its saved variants.', flush=True)
        return
    source = Path(source)
    protocol = {'source': str(source), 'source_sha256': sha256(source), 'seed': seed,
                'predictions': 1, 'variants': ['raw_native', 'raw_transfer', 'post_native', 'post_transfer'],
                'policy': 'One saved prediction; paired postprocess and transfer variants. No quality-based resampling.',
                'script_sha256': sha256('experiments/remote_skintokens_ablation.py')}
    path = OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise RuntimeError('Experiment protocol changed; inspect saved state before resuming')
    dump(path, protocol)
    b = RunPodBackend(Settings(runpod_auto_start=False))
    if b.find_pod() is None:
        raise RuntimeError('Existing configured pod is missing')
    started = time.monotonic()
    try:
        b.up(wait_setup=False, log=lambda s: print(s, flush=True))
        c = b.client(ensure_setup=False)
        if not c.health()['markers'].get('.skintokens_done'):
            raise RuntimeError('Existing SkinTokens environment is not prepared')
        def retry_io(fn):
            # Proxy readiness can briefly lag health after a pod resumes. Only
            # retry idempotent file/read operations, never job submission.
            for attempt in range(6):
                try:
                    return fn()
                except (httpx.HTTPError, OSError):
                    if attempt == 5:
                        raise
                    time.sleep(3)
        existing = retry_io(lambda: c.exec('sha256sum '+shlex.quote(REMOTE+'/input.glb'), timeout=30))
        if existing['rc'] != 0 or existing['stdout'].split()[0] != protocol['source_sha256']:
            retry_io(lambda: c.put(source, REMOTE+'/input.glb'))
        retry_io(lambda: c.put(Path('experiments/remote_skintokens_ablation.py'), REMOTE+'/ablation.py'))
        job_path = OUT/'job.json'
        jid = None
        if job_path.exists():
            jid = json.loads(job_path.read_text())['id']
            previous = retry_io(lambda: c.job_status(jid, tail=20000))
            # Agent jobs live in memory and disappear when the pod stops. A
            # locally persisted terminal receipt can establish the old outcome.
            receipt = OUT/'last_job_status.json'
            if previous['status'] == 'unknown' and receipt.exists():
                saved = json.loads(receipt.read_text())
                if saved.get('id') == jid:
                    previous = saved
            # A cold persistent volume can exceed the Blender service deadline.
            # Retry this specific pre-inference curl failure only once; never
            # infer permission to resample from a missing final output.
            if previous['status'] == 'failed' and previous.get('rc') == 7:
                retry_path = OUT/'startup_retry.json'
                if retry_path.exists() or c.exists(REMOTE+'/prediction_started.json') or c.exists(REMOTE+'/raw_prediction.pt'):
                    raise RuntimeError('Startup retry is not eligible; retain the existing prediction/job')
                dump(retry_path, {'previous_job': previous, 'reason': 'curl startup failure before prediction marker', 'retry_budget': 1})
                jid = None
        if jid is None:
            cmd = ('cd /workspace/SkinTokens && '
                   'if ! curl -sf localhost:59876/ping >/dev/null; then '
                   '(nohup /workspace/venvs/skintokens/bin/python bpy_server.py >> /workspace/animagic/bpy_server.log 2>&1 &); '
                   'for i in $(seq 1 300); do curl -sf localhost:59876/ping >/dev/null && break; sleep 5; done; fi && '
                   'curl -sf localhost:59876/ping >/dev/null && '
                   '/workspace/venvs/skintokens/bin/python -u '+shlex.quote(REMOTE+'/ablation.py'))
            jid = c.job(cmd, env={'ANIMAGIC_ABLATION_OUT': REMOTE, 'ANIMAGIC_ABLATION_SEED': str(seed)})
            dump(job_path, {'id': jid, 'pod': b.state['pod_id']})
        print('Paired rig job', jid, flush=True)
        try:
            status = c.wait_job(jid, timeout=2700, log=lambda s: print(s, flush=True), label='SkinTokens ablation')
        finally:
            final_job = retry_io(lambda: c.job_status(jid, tail=200000))
            dump(OUT/'last_job_status.json', final_job)
            (OUT/'remote.log').write_text(final_job['log_tail'])
        filenames = ['environment.json', 'result.json', 'prediction_started.json', 'raw_prediction.pt',
                     'prediction_raw.npz', 'prediction_post.npz']+[v+'.glb' for v in protocol['variants']]
        for filename in filenames:
            retry_io(lambda: c.get(REMOTE+'/'+filename, OUT/filename))
        hashes = retry_io(lambda: c.exec("find -L /workspace/SkinTokens/experiments -name '*.ckpt' -type f -exec sha256sum {} +", timeout=180))
        dump(OUT/'checkpoint_hashes.json', {'rc': hashes['rc'], 'sha256sum': hashes['stdout']})
        result = json.loads((OUT/'result.json').read_text())
        if not result.get('complete'):
            raise RuntimeError('Paired exports incomplete')
        dump(OUT/'complete.json', {'seconds': time.monotonic()-started, 'job': status['status'],
                                  'artifacts': {n: sha256(OUT/n) for n in filenames}})
    finally:
        b.stop()
        pod = b.find_pod()
        state = pod.get('desiredStatus') if pod else None
        dump(OUT/'pod_final.json', {'status': state})
        print('GPU final status', state, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/goat-fresh/source_decimated.glb'))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--remote', default=REMOTE)
    parser.add_argument('--seed', type=int, default=20260910)
    main(**vars(parser.parse_args()))
