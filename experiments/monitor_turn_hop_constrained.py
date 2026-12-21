"""Attach to the existing continuation; compact status avoids exec's20KB limit."""
from pathlib import Path
import sys,json,time,subprocess,os,signal,hashlib,shlex
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
P=ROOT/'experiments/out/dog_turn_hop_constrained';CASE='/tmp/animagic_turn_hop_constrained_continue'
for line in subprocess.check_output(['ps','-axo','pid=,args='],text=True).splitlines():
 fields=line.strip().split()
 if len(fields)>=3 and Path(fields[1]).name.startswith('python') and fields[-1]=='experiments/continue_turn_hop_constrained.py':os.kill(int(fields[0]),signal.SIGKILL)
b=RunPodBackend(Settings());c=b.client(ensure_setup=False,log=lambda x:None);job=json.loads((P/'continuation-job.json').read_text());started=time.time()
def save(n,x):(P/n).write_text(json.dumps(x,indent=2)+'\n')
def retry(f):
 for i in range(12):
  try:return f()
  except Exception:
   if i==11:raise
   time.sleep(3)
code="import json; from pathlib import Path; r=json.loads(Path("+repr(CASE+'/run-record.json')+").read_text()); print(json.dumps({k:r.get(k) for k in ['status','started','decodes','continuation','error','error_type']}))"
try:
 last=None
 while time.time()-started<900:
  result=retry(lambda:c.exec('/workspace/animagic_actionmesh/venv/bin/python -c '+shlex.quote(code),timeout=20));assert result['rc']==0
  r=json.loads(result['stdout']);save('progress.json',r)
  if r['status']!=last:print('Worker:',r['status'],flush=True);last=r['status']
  if r['status']=='completed_needs_visual_review':break
  if r['status']=='failed':raise RuntimeError(r.get('error','worker failed'))
  j=retry(lambda:c.job_status(job['job'],tail=0))
  if j.get('rc') is not None and j['rc']!=0:raise RuntimeError('Worker exited: '+str(j['rc']))
  # Do not trust a stale server running flag when its process is gone.
  if c.exec('test -d /proc/'+str(j['pid']),timeout=20)['rc']!=0:raise RuntimeError('Worker process disappeared without completion')
  time.sleep(15)
 else:raise TimeoutError('Continuation monitor deadline exceeded')
 retry(lambda:c.get(CASE+'/manifest.json',P/'manifest.json'))
 manifest=json.loads((P/'manifest.json').read_text())
 for name,digest in manifest.items():
  assert not Path(name).is_absolute() and '..' not in Path(name).parts
  retry(lambda:c.get(CASE+'/'+name,P/name))
  assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest,name
 save('output-recovery.json',dict(status='all_manifest_files_retrieved_and_hash_verified',files=len(manifest),continued_existing_worker=True));print('Retrieved and hash-verified',len(manifest),'files',flush=True)
finally:
 try:(P/'remote.log').write_text(c.job_status(job['job'],tail=150000)['log_tail'])
 except Exception:pass
 if not (P/'output-recovery.json').exists():
  try:
   snap=c.exec('tar -czf /tmp/turn-hop-final-snapshot.tar.gz -C '+CASE+' .',timeout=120)
   if snap['rc']==0:c.get('/tmp/turn-hop-final-snapshot.tar.gz',P/'continuation-snapshot.tar.gz')
  except Exception:pass
 for name in ['run-record.json','failure-traceback.txt']:
  try:c.get(CASE+'/'+name,P/name)
  except Exception:pass
 for i in range(6):
  q=retry(b.find_pod)
  if q and q.get('desiredStatus')=='EXITED':break
  try:b.rp.stop_pod(job['pod'])
  except Exception:pass
  time.sleep(5)
 q=retry(b.find_pod);save('gpu-stop.json',dict(status=q.get('desiredStatus') if q else 'missing',pod=job['pod'],time=time.time(),monitor_seconds=time.time()-started,continuation_seconds=time.time()-job['start']));assert q and q['desiredStatus']=='EXITED';print('GPU stopped',flush=True)
