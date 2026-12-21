"""Run a small SV4D 2.0 novel-view test on the existing RunPod, then stop it.

Input preparation and setup are documented in docs/sv4d-trial.md. The fal model
catalog did not list SV4D 2.0; this experiment uses the public upstream checkpoint.
"""
import argparse
import json
import re
from pathlib import Path
import sys
import time
from uuid import uuid4

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--setup', action='store_true', help='Resume the existing pod and run isolated setup first')
    parser.add_argument('--out', type=Path, default=Path('experiments/out/sv4d'))
    parser.add_argument('--input', type=Path, default=Path('experiments/out/sv4d/raccoon_input.mp4'))
    parser.add_argument('--case', default='', help='Separate remote experiment directory')
    args = parser.parse_args()
    if args.case and not re.fullmatch(r'[a-z0-9_]+', args.case):
        parser.error('--case must contain only lowercase letters, digits and underscores')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base = '/workspace/animagic/sv4d'
    remote = base + ('/' + args.case if args.case else '')
    backend = RunPodBackend(Settings())
    client = None
    try:
        if args.setup:
            if backend.find_pod() is None:
                raise RuntimeError('This experiment requires the existing Animagic pod')
            backend.up(wait_setup=False)
        client = backend.client(ensure_setup=False)
        if args.setup:
            # The proxy can briefly report healthy before file routing is ready.
            for source, target in [(Path('experiments/setup_sv4d.sh'), 'setup.sh'),
                                   (args.input, 'raccoon_input.mp4')]:
                for attempt in range(5):
                    try:
                        client.put(source, f'{remote}/{target}')
                        break
                    except httpx.HTTPError:
                        if attempt == 4:
                            raise
                        time.sleep(10)
            job = client.job(f'bash {remote}/setup.sh', env={
                'HF_HOME': '/workspace/weights/sv4d/hf_cache', 'HF_HUB_ENABLE_HF_TRANSFER': '0'})
            (out/'setup_job.txt').write_text(job)
        client.wait_job((out/'setup_job.txt').read_text().strip(), timeout=1800,
                        poll=15, log=print, label='SV4D setup')
        # Upstream numbers outputs by existing files. A unique directory prevents a
        # repeated experiment from downloading the old 000000 result after a new run.
        remote_output = f'{remote}/outputs/{uuid4().hex[:12]}'
        (out/'remote_output.txt').write_text(remote_output)
        cmd = ('/tmp/animagic-sv4d-venv/bin/python -u scripts/sampling/simple_video_sample_4d2.py '
               f'--input_path {remote}/raccoon_input.mp4 '
               '--model_path /workspace/weights/sv4d/sv4d2.safetensors '
               f'--output_folder {remote_output} --num_steps 50 --n_frames 21 '
               '--encoding_t 1 --decoding_t 1 --img_size 576 --seed 23')
        job = client.job(cmd, cwd=f'{base}/generative-models', env={
            'HF_HOME': '/workspace/weights/sv4d/hf_cache', 'HF_HUB_ENABLE_HF_TRANSFER': '0',
            'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8'})
        (out/'inference_job.txt').write_text(job)
        print('Inference job:', job, flush=True)
        status = client.wait_job(job, timeout=1800, poll=15, log=print, label='SV4D inference')
        (out/'inference_status.json').write_text(json.dumps(status, indent=2))
        for name in ['000000_process_input.mp4'] + [f'000000_v{v:03d}.mp4' for v in range(1, 5)]:
            client.get(f'{remote_output}/sv4d2/{name}', out/'outputs'/name)
        client.get(f'{base}/upstream_commit.txt', out/'upstream_commit.txt')
        client.get(status['log'], out/'inference.log')
        print('Downloaded input and four generated views.', flush=True)
    except Exception as exc:
        (out/'failure.txt').write_text(str(exc))
        raise
    finally:
        if client is not None:
            for stage in ['setup', 'inference']:
                job_file = out/f'{stage}_job.txt'
                if job_file.exists():
                    try:
                        status = client.job_status(job_file.read_text().strip())
                        client.get(status['log'], out/f'{stage}.log')
                    except Exception as exc:
                        print(f'Could not collect {stage} log: {type(exc).__name__}', flush=True)
        backend.stop()
        pod = backend.find_pod()
        status = pod.get('desiredStatus') if pod else None
        (out/'pod_final_status.json').write_text(json.dumps({'status': status}))
        print('Pod status:', status, flush=True)


if __name__ == '__main__':
    main()
