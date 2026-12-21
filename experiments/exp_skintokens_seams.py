"""Run the bounded seam test on the existing pod and stop it in all cases."""
import json
import argparse
import shlex
from pathlib import Path
import time

import httpx
import numpy as np

from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.stages.motion_quality import sha256
from experiments.skintokens_seams import seam_surface

OUT = Path('experiments/out/skintokens_seam_test')
BASE = Path('experiments/out/skintokens_ablation')
REMOTE = '/workspace/animagic/skintokens_goat_seams'


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2)+'\n')


def main(out=OUT, base=BASE, remote=REMOTE, remote_base="/workspace/animagic/skintokens_goat_ablation"):
    OUT, BASE, REMOTE = Path(out), Path(base), remote
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'complete.json').exists():
        saved = json.loads((OUT/'protocol.json').read_text())
        if saved['raw_sha256'] != sha256(BASE/'prediction_raw.npz'):
            raise RuntimeError('Completed seam output belongs to another prediction; use a new output directory')
        print('Reusing completed seam test; no GPU startup.', flush=True)
        return
    raw = np.load(BASE/'prediction_raw.npz')
    surface, topology = seam_surface(raw['vertices'], raw['faces'], raw['skin'])
    if topology['max_input_weight_change'] > 1e-12:
        raise ValueError('Raw seam weights differ; averaging would change the experiment control')
    np.savez_compressed(OUT/'surface.npz', **surface)
    dump(OUT/'topology.json', topology)
    protocol = {'new_predictions': 0, 'raw_sha256': sha256(BASE/'prediction_raw.npz'),
                'surface_sha256': sha256(OUT/'surface.npz'), 'voxel_resolution': 196,
                'remote_script_sha256': sha256('experiments/remote_skintokens_seams.py'),
                'seam_script_sha256': sha256('experiments/skintokens_seams.py'),
                'policy': 'Exact edge-supported seam joins on a rigging copy; original render mesh retained. Same saved prediction and frozen voxel coordinates.'}
    if (OUT/'protocol.json').exists() and json.loads((OUT/'protocol.json').read_text()) != protocol:
        raise RuntimeError('Protocol differs from saved run; inspect before resuming')
    dump(OUT/'protocol.json', protocol)
    print('Rigging surface:', topology, flush=True)
    b = RunPodBackend(Settings(runpod_auto_start=False))
    if b.find_pod() is None:
        raise RuntimeError('Existing configured pod missing')
    started = time.monotonic()
    try:
        b.up(wait_setup=False, log=lambda s: print(s, flush=True))
        c = b.client(ensure_setup=False)
        def retry_io(fn):
            for attempt in range(6):
                try:
                    return fn()
                except (httpx.HTTPError, OSError):
                    if attempt == 5:
                        raise
                    time.sleep(3)
        check = retry_io(lambda: c.exec('sha256sum '+shlex.quote(remote_base+'/prediction_raw.npz')))
        if check['rc'] != 0 or check['stdout'].split()[0] != protocol['raw_sha256']:
            raise RuntimeError('Saved remote prediction missing or changed')
        retry_io(lambda: c.put(OUT/'surface.npz', REMOTE+'/surface.npz'))
        retry_io(lambda: c.put(Path('experiments/remote_skintokens_seams.py'), REMOTE+'/run.py'))
        job_path = OUT/'job.json'
        if job_path.exists():
            jid = json.loads(job_path.read_text())['id']
        else:
            jid = c.job('cd /workspace/SkinTokens && /workspace/venvs/skintokens/bin/python -u '+shlex.quote(REMOTE+'/run.py'), env={'ANIMAGIC_SEAMS_OUT': REMOTE, 'ANIMAGIC_SEAMS_BASE': remote_base})
            dump(job_path, {'id': jid, 'pod': b.state['pod_id']})
        status = c.wait_job(jid, timeout=1800, log=lambda s: print(s, flush=True), label='Seam test')
        (OUT/'remote.log').write_text(c.job_status(jid, tail=200000)['log_tail'])
        files = ['prediction_control.npz', 'prediction_seam.npz', 'voxels.npz', 'result.json']
        for name in files:
            retry_io(lambda: c.get(REMOTE+'/'+name, OUT/name))
        if not json.loads((OUT/'result.json').read_text()).get('complete'):
            raise RuntimeError('Remote test incomplete')
        dump(OUT/'complete.json', {'seconds': time.monotonic()-started, 'job': status['status'],
                                  'artifacts': {name: sha256(OUT/name) for name in files}})
    finally:
        b.stop()
        pod = b.find_pod()
        state = pod.get('desiredStatus') if pod else None
        dump(OUT/'pod_final.json', {'status': state})
        print('GPU final status', state, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--remote', default=REMOTE)
    parser.add_argument('--remote-base', default='/workspace/animagic/skintokens_goat_ablation')
    main(**vars(parser.parse_args()))
