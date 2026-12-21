"""Local CoTracker adapter for evaluation using an existing repo and checkpoint cache."""
from pathlib import Path
import os
import subprocess
import sys


class LocalTracker:
    name = 'local-cotracker'

    def __init__(self, device='mps'):
        self.device = device
        hub = Path.home()/'.cache/torch/hub'
        self.repo = hub/'facebookresearch_co-tracker_main'
        self.checkpoint = hub/'checkpoints/scaled_offline.pth'
        if not (self.repo/'cotracker/predictor.py').exists() or not self.checkpoint.exists():
            raise FileNotFoundError('Local CoTracker source/checkpoint cache is missing')

    def track(self, video, queries, out_dir, *, max_width=1280, log_dir=None, **context):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir/'tracks.npz'
        script = Path(__file__).resolve().parents[1]/'animagic/remote/runpod_track.py'
        cmd = [sys.executable, str(script), '--video', str(video), '--queries', str(queries),
               '--out', str(dest), '--max-width', str(max_width), '--device', self.device]
        if context.get('crop'):
            cmd += ['--crop', str(context['crop'])]
        if context.get('backward'):
            cmd += ['--backward']
        env = dict(os.environ, COTRACKER_CKPT=str(self.checkpoint), PYTORCH_ENABLE_MPS_FALLBACK='1')
        env['PYTHONPATH'] = str(self.repo) + os.pathsep + env.get('PYTHONPATH', '')
        with (out_dir/'local_tracker.log').open('w') as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return dest
