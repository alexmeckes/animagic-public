"""Explicit test backend: same pipeline with preserved rigging-stage evidence."""
import json
from pathlib import Path
import time

import httpx

from animagic.backends.runpod_backend import RunPodBackend
from animagic.stages.motion_quality import sha256


class SurfaceRigBackend(RunPodBackend):
    def rig(self,mesh,out_dir,*,use_skeleton=False,log_dir=None):
        if use_skeleton:
            raise ValueError('Held-out test expects an unrigged model')
        out_dir.mkdir(parents=True,exist_ok=True)
        client=self.client(marker='.skintokens_done')
        remote='/workspace/animagic/surface_rigs/'+sha256(mesh)[:20]
        def io(fn):
            for attempt in range(6):
                try:return fn()
                except (httpx.HTTPError,OSError):
                    if attempt==5:raise
                    time.sleep(3)
        io(lambda:client.put(mesh,remote+'/input.glb'))
        io(lambda:client.put(Path('animagic/surface.py'),remote+'/surface.py'))
        io(lambda:client.put(Path('experiments/remote_surface_rig.py'),remote+'/run.py'))
        path=out_dir/'surface_job.json'
        if path.exists():
            job=json.loads(path.read_text())['id']
        else:
            py='/workspace/venvs/skintokens/bin/python'
            command=('cd /workspace/SkinTokens && export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 && '
                     'if ! curl -sf localhost:59876/ping >/dev/null; then '
                     f'(nohup {py} bpy_server.py >> /workspace/animagic/bpy_server.log 2>&1 &); '
                     'for i in $(seq 1 120); do curl -sf localhost:59876/ping >/dev/null && break; sleep 5; done; fi && '
                     f'curl -sf localhost:59876/ping >/dev/null && {py} -u {remote}/run.py --directory {remote}')
            job=client.job(command,env={'HF_TOKEN':self.s.hf_token or ''})
            path.write_text(json.dumps({'id':job,'directory':remote,'input_sha256':sha256(mesh),
                                        'surface_sha256':sha256('animagic/surface.py')},indent=2)+'\n')
        try:
            client.wait_job(job,timeout=1800,label='surface rig',log=lambda x:print(x,flush=True))
        finally:
            if log_dir:
                log_dir.mkdir(parents=True,exist_ok=True)
                (log_dir/'surface_rig.log').write_text(client.job_status(job,tail=200000).get('log_tail',''))
        files=['raw_prediction.pt','prediction_raw.npz','prediction_surface.npz','surface.npz','raw.glb','surface.glb','result.json']
        evidence=out_dir/'prediction';evidence.mkdir(exist_ok=True)
        for name in files:
            io(lambda:client.get(remote+'/'+name,evidence/name))
        result=json.loads((evidence/'result.json').read_text())
        if not result.get('complete'):raise RuntimeError('Surface rig incomplete')
        (out_dir/'rigged.glb').write_bytes((evidence/'surface.glb').read_bytes())
        (evidence/'hashes.json').write_text(json.dumps({n:sha256(evidence/n) for n in files},indent=2)+'\n')
        return out_dir/'rigged.glb'
