"""One cached-environment dog run; retrieve outputs and stop the pod on every exit."""
from pathlib import Path
import sys,json,time,tarfile
import httpx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
OUT=ROOT/'experiments/out/dog_actionmesh_jump';REMOTE='/workspace/animagic_actionmesh';CASE=REMOTE+'/cases/dog_jump'
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def retry_read(fn):
 for i in range(8):
  try:return fn()
  except (httpx.HTTPError,OSError):
   if i==7:raise
   time.sleep(3)
def main():
 assert json.loads((OUT/'source-review.json').read_text())['gpu_decision']=='proceed', 'Source review required'
 assert not (OUT/'remote-job.json').exists(),'Reconcile existing job; do not resubmit'
 b=RunPodBackend(Settings());p=b.find_pod();assert p and p['desiredStatus']=='EXITED','Expected stopped dedicated pod';c=None;jid=None
 try:
  started=time.time();b.up(wait_setup=False);c=b.client(ensure_setup=False);assert not any(j.get('status')=='running' for j in retry_read(c.jobs)),'Shared pod has another active job'
  # No reinstall: require the exact previously completed cached environment.
  pre=c.exec(f'test -x {REMOTE}/venv/bin/python && test -d {REMOTE}/source/actionmesh && test ! -e {CASE}/run-record.json',timeout=30);assert pre['rc']==0, 'Cached environment or fresh-case guard failed'
  c.put(OUT/'input.tar.gz',REMOTE+'/dog-jump-input.tar.gz');c.put(ROOT/'experiments/run_dog_jump_gpu.py',REMOTE+'/run_dog_jump_gpu.py')
  cmd=f'mkdir -p {CASE} && tar --no-same-owner --no-same-permissions -xzf {REMOTE}/dog-jump-input.tar.gz -C {CASE} && cd {REMOTE}/source && timeout 1800 {REMOTE}/venv/bin/python {REMOTE}/run_dog_jump_gpu.py && tar -czf {REMOTE}/dog-jump-result.tar.gz -C {CASE} output run-record.json'
  jid=c.job(cmd,env={'HF_TOKEN':b.s.hf_token or '', 'HF_HUB_DISABLE_XET':'1','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1','ANIMAGIC_FPS':str(json.loads((OUT/'input-provenance.json').read_text())['output_fps'])});save('remote-job.json',dict(job=jid,pod=p['id'],startup_seconds=time.time()-started,start=time.time(),max_job_seconds=1800))
  c.wait_job(jid,timeout=1900,poll=15,log=lambda x:print(x,flush=True),label='Dog ActionMesh');c.get(REMOTE+'/dog-jump-result.tar.gz',OUT/'result.tar.gz')
  with tarfile.open(OUT/'result.tar.gz') as archive:archive.extractall(OUT,filter='data')
 finally:
  if c and jid:
   try:(OUT/'remote.log').write_text(c.job_status(jid,tail=150000)['log_tail'])
   except Exception:pass
   try:c.get(CASE+'/run-record.json',OUT/'run-record.json')
   except Exception:pass
  b.stop();p=b.find_pod();save('gpu-stop.json',dict(status=p.get('desiredStatus') if p else 'missing',time=time.time()));print('GPU stopped',flush=True)
if __name__=='__main__':main()
