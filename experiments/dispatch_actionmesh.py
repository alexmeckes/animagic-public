"""Bounded remote run, result download and GPU stop even on failure."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
OUT=ROOT/'experiments/out/raccoon_actionmesh';REMOTE='/workspace/animagic_actionmesh'
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def main():
    b=RunPodBackend(Settings());jid=None;c=None
    try:
        c=b.client(ensure_setup=False)
        jobs=c.jobs();assert not any(j.get('status')=='running' for j in jobs),'Other job running; do not stop a shared busy pod.'
        for local,remote in [(OUT/'input.tar.gz','input.tar.gz'),(OUT/'source.tar.gz','source.tar.gz'),(ROOT/'experiments/setup_actionmesh_gpu.sh','setup.sh'),(ROOT/'experiments/run_actionmesh_gpu.py','run_actionmesh_gpu.py')]:c.put(local,f'{REMOTE}/{remote}')
        jid=c.job(f'timeout 2400 bash {REMOTE}/setup.sh',env={'HF_TOKEN':b.s.hf_token or '', 'HF_HUB_DISABLE_XET':'1','PYTHONUNBUFFERED':'1'})
        save('remote-job.json',dict(job=jid,pod=b.state['pod_id'],start=time.time(),max_job_seconds=2400))
        c.wait_job(jid,timeout=2500,poll=15,log=lambda x:print(x,flush=True),label='ActionMesh')
        c.get(f'{REMOTE}/raccoon-result.tar.gz',OUT/'result.tar.gz');save('download.json',dict(status='downloaded',bytes=(OUT/'result.tar.gz').stat().st_size))
    finally:
        if c and jid:
            try:(OUT/'remote.log').write_text(c.job_status(jid,tail=150000)['log_tail'])
            except Exception:pass
            try:c.get(f'{REMOTE}/cases/raccoon/run-record.json',OUT/'run-record.json')
            except Exception:pass
        # This task resumed the previously stopped dedicated pod.
        b.stop();save('gpu-stop.json',dict(requested=True,time=time.time()));print('GPU stop requested.',flush=True)
if __name__=='__main__':main()
