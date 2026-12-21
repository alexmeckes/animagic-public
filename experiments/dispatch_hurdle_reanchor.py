"""One hurdle inference, writable-container output, guaranteed pod stop and receipts."""
from pathlib import Path
import sys,json,time,tarfile,shlex
import httpx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_reanchor';REMOTE='/workspace/animagic_actionmesh';CASE='/tmp/animagic_dog_hurdle_reanchor'
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def read_retry(fn):
 for i in range(30):
  try:return fn()
  except (httpx.HTTPError,OSError,KeyError):
   if i==29:raise
   time.sleep(5)
def main():
 review=json.loads((OUT/'source-review.json').read_text());assert review['gpu_decision']=='proceed'
 import hashlib
 assert review['source_sha256']==hashlib.sha256((OUT/'source.mp4').read_bytes()).hexdigest()
 cr=json.loads((OUT/'conditioning-review.json').read_text());assert cr['gpu_decision']=='proceed'
 assert cr['input_provenance_sha256']==hashlib.sha256((OUT/'input-provenance.json').read_bytes()).hexdigest()
 ip=json.loads((OUT/'input-provenance.json').read_text())
 assert all(hashlib.sha256((OUT/'input'/n).read_bytes()).hexdigest()==v for n,v in ip['input_hashes'].items())
 assert not (OUT/'remote-job.json').exists(),'Reconcile existing request; never blindly resubmit'
 worker=OUT/'executed-scripts/gpu.py';worker.parent.mkdir(exist_ok=True);worker.write_text((ROOT/'experiments/run_hurdle_reanchor_gpu.py').read_text())
 b=RunPodBackend(Settings());find_pod_once=b.find_pod;b.find_pod=lambda:read_retry(find_pod_once);p=b.find_pod();assert p and p['desiredStatus']=='EXITED','Expected stopped dedicated pod';c=None;jid=None;started=time.time()
 try:
  b.up(wait_setup=False);c=b.client(ensure_setup=False)
  assert not any(j.get('status')=='running' for j in read_retry(c.jobs)),'Existing active job'
  precode="import os,shutil,json; from pathlib import Path; p=Path('/tmp/animagic_hurdle_write_probe'); f=shutil.disk_usage('/tmp').free; assert f>4*1024**3, 'Need 4GiB writable output space'; p.write_bytes(b'x'*(16*1024**2)); p.unlink(); q=Path('/workspace/animagic_actionmesh/hurdle-quota-probe'); q.write_bytes(b'x'*(16*1024**2)); q.unlink(); print(json.dumps({'tmp_free_bytes':f,'write_probe_bytes':16*1024**2}))"
  pre=read_retry(lambda:c.exec(f'test -x {REMOTE}/venv/bin/python && test -d {REMOTE}/source/actionmesh && test ! -e {CASE}/run-record.json && {REMOTE}/venv/bin/python -c '+shlex.quote(precode),timeout=30))
  save('gpu-storage-preflight.json',pre);assert pre['rc']==0,'Cache or writable storage preflight failed'
  read_retry(lambda:c.put(OUT/'input.tar.gz','/tmp/dog-hurdle-reanchor-input.tar.gz'));read_retry(lambda:c.put(worker,'/tmp/run_dog_hurdle_reanchor_gpu.py'))
  cmd=f'mkdir -p {CASE} && tar --no-same-owner --no-same-permissions -xzf /tmp/dog-hurdle-reanchor-input.tar.gz -C {CASE} && cd {REMOTE}/source && timeout 1500 {REMOTE}/venv/bin/python /tmp/run_dog_hurdle_reanchor_gpu.py'
  save('remote-job.json',dict(status='submitting',submitted=time.time(),command=cmd,pod=p['id']))
  jid=c.job(cmd,env={'HF_TOKEN':b.s.hf_token or '', 'HF_HUB_DISABLE_XET':'1','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1','ANIMAGIC_FPS':str(json.loads((OUT/'input-provenance.json').read_text())['output_fps'])})
  save('remote-job.json',dict(status='submitted',job=jid,pod=p['id'],startup_seconds=time.time()-started,start=time.time(),max_job_seconds=1500))
  deadline=time.time()+1600
  while True:
   if time.time()>deadline:raise TimeoutError('Hurdle runtime exceeded bound')
   probe=read_retry(lambda:c.exec('cat '+CASE+'/run-record.json',timeout=20))
   if probe['rc']==0:
    rr=json.loads(probe['stdout']); print('Worker state:',rr['status'],flush=True)
    if rr['status']=='failed':
     c.get(CASE+'/failure-traceback.txt',OUT/'failure-traceback.txt'); raise RuntimeError('Worker failed: '+rr.get('error_type','unknown'))
    if rr['status']=='completed_needs_visual_review':break
   js=read_retry(lambda:c.job_status(jid,tail=2000))
   if js.get('rc') is not None and js['rc']!=0:
    raise RuntimeError('Worker exited before completed record; inspect remote.log')
   time.sleep(20)
  read_retry(lambda:c.get(CASE+'/manifest.json',OUT/'manifest.json'))
  manifest=json.loads((OUT/'manifest.json').read_text())
  for name,digest in manifest.items():
   read_retry(lambda:c.get(CASE+'/'+name,OUT/name))
   assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest,name
  save('output-recovery.json',dict(status='all_manifest_files_retrieved_and_hash_verified',files=len(manifest),model_reruns=0))
 finally:
  if c and jid:
   try:(OUT/'remote.log').write_text(c.job_status(jid,tail=150000)['log_tail'])
   except Exception:pass
   try:c.get(CASE+'/run-record.json',OUT/'run-record.json')
   except Exception:pass
  for stop_attempt in range(6):
   p=b.find_pod()
   if p and p.get('desiredStatus')=='EXITED':break
   try:b.rp.stop_pod(p['id'])
   except (httpx.HTTPError,OSError,KeyError):pass
   time.sleep(5)
  p=b.find_pod();save('gpu-stop.json',dict(status=p.get('desiredStatus') if p else 'missing',time=time.time(),session_seconds=time.time()-started));assert p and p['desiredStatus']=='EXITED';print('GPU stopped',flush=True)
if __name__=='__main__':main()
