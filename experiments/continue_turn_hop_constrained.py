"""One bounded cached decoder session, manifest verification, guaranteed pod stop."""
from pathlib import Path
import sys,json,time,shlex,hashlib
import httpx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
OUT=ROOT/'experiments/out/dog_turn_hop_constrained';REMOTE='/workspace/animagic_actionmesh';CASE='/tmp/animagic_turn_hop_constrained_continue'
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_retry(fn):
 for i in range(12):
  try:return fn()
  except (httpx.HTTPError,OSError,KeyError):
   if i==11:raise
   time.sleep(5)
def main():
 protocol=json.loads((OUT/'protocol.json').read_text())
 assert all(sha(ROOT/n)==h for n,h in protocol['frozen_inputs'].items())
 assert not (OUT/'continuation-job.json').exists(),'Reconcile existing submission; do not submit twice'
 b=RunPodBackend(Settings());p=read_retry(b.find_pod)
 assert p and p['id']=='9863e71m70hkst' and p['desiredStatus'] in ['EXITED','RUNNING'],'Expected dedicated existing pod'
 pid=p['id'];c=None;jid=None;started=time.time()
 try:
  b.up(wait_setup=False);c=b.client(ensure_setup=False)
  # The quota-failed job has stale server status; verify its process is gone.
  old=json.loads((OUT/'remote-job.json').read_text())
  old_job=read_retry(lambda:c.job_status(old['job'],tail=0))
  assert c.exec('test ! -d /proc/'+str(old_job['pid']),timeout=20)['rc']==0,'Old worker still exists'
  code="import shutil,json; from pathlib import Path; f=shutil.disk_usage('/tmp').free; assert f>2*1024**3; p=Path('/workspace/animagic_actionmesh/turn-hop-constrained-probe'); p.write_bytes(b'x'*(16*1024**2));p.unlink(); print(json.dumps({'tmp_free_bytes':f}))"
  pre=read_retry(lambda:c.exec(f'test -x {REMOTE}/venv/bin/python && test -d {REMOTE}/source/actionmesh && test -e {CASE}/run-record.json && test ! -e {CASE}/run-record-before-quota.json && {REMOTE}/venv/bin/python -c '+shlex.quote(code),timeout=30))
  save('gpu-storage-preflight.json',pre);assert pre['rc']==0,'Cached runtime or storage unavailable'
  c.put(OUT/'protocol.json',CASE+'/protocol.json')
  c.put(OUT/'scripts/continue_turn_hop_constrained_gpu.py',CASE+'/scripts/continue_turn_hop_constrained_gpu.py')
  cmd=f'cd {REMOTE}/source && timeout 1500 {REMOTE}/venv/bin/python {CASE}/scripts/continue_turn_hop_constrained_gpu.py'
  save('continuation-job.json',dict(status='submitting',time=time.time(),pod=pid,command=cmd))
  jid=c.job(cmd,env={'HF_TOKEN':b.s.hf_token or '', 'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_XET':'1','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
  save('continuation-job.json',dict(status='submitted',job=jid,pod=pid,start=time.time(),startup_seconds=time.time()-started,max_job_seconds=1500))
  deadline=time.time()+1600;last=None
  while time.time()<deadline:
   js=read_retry(lambda:c.job_status(jid,tail=1000))
   probe_code="import json;from pathlib import Path;r=json.loads(Path("+repr(CASE+'/run-record.json')+").read_text());print(json.dumps({k:r.get(k) for k in ['status','started','decodes','error','error_type']}))"
   probe=read_retry(lambda:c.exec(REMOTE+'/venv/bin/python -c '+shlex.quote(probe_code),timeout=20))
   if probe['rc']==0:
    try: rr=json.loads(probe['stdout'])
    except json.JSONDecodeError:
     if js.get('status')=='running':
      time.sleep(1);continue
     raise
    save('progress.json',rr)
    if rr['status']!=last:print('Worker:',rr['status'],flush=True);last=rr['status']
   if js.get('status') in ['done','failed','unknown']:
    assert js.get('rc')==0,'Worker failed; inspect retrieved remote.log'
    assert rr['status']=='completed_needs_visual_review'
    break
   time.sleep(15)
  else:raise TimeoutError('Bounded worker deadline exceeded')
  read_retry(lambda:c.get(CASE+'/manifest.json',OUT/'manifest.json'))
  manifest=json.loads((OUT/'manifest.json').read_text())
  for name,digest in manifest.items():
   assert not Path(name).is_absolute() and '..' not in Path(name).parts
   read_retry(lambda:c.get(CASE+'/'+name,OUT/name));assert sha(OUT/name)==digest,name
  save('output-recovery.json',dict(status='all_manifest_files_retrieved_and_hash_verified',files=len(manifest),model_reruns=0));print('Outputs retrieved and verified',flush=True)
 finally:
  if c and jid:
   try:(OUT/'remote.log').write_text(c.job_status(jid,tail=150000)['log_tail'])
   except Exception:pass
   # Retrieve a final snapshot even if the worker fails before its manifest.
   if not (OUT/'output-recovery.json').exists():
    try:
     snap=c.exec('tar -czf /tmp/turn-hop-continuation-snapshot.tar.gz -C '+CASE+' .',timeout=120)
     if snap['rc']==0:c.get('/tmp/turn-hop-continuation-snapshot.tar.gz',OUT/'continuation-snapshot.tar.gz')
    except Exception:pass
   for name in ['run-record.json','failure-traceback.txt']:
    try:c.get(CASE+'/'+name,OUT/name)
    except Exception:pass
  for attempt in range(6):
   current=read_retry(b.find_pod)
   if current and current['id']==pid and current.get('desiredStatus')=='EXITED':break
   try:b.rp.stop_pod(pid)
   except (httpx.HTTPError,OSError,KeyError):pass
   time.sleep(5)
  current=read_retry(b.find_pod)
  save('gpu-stop.json',dict(pod=pid,status=current.get('desiredStatus') if current else 'missing',session_seconds=time.time()-started))
  assert current and current['id']==pid and current['desiredStatus']=='EXITED'
  print('GPU stopped',flush=True)
if __name__=='__main__':main()
