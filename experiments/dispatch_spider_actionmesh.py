"""Bounded predictor adaptation with retrieval and guaranteed GPU stop."""
from pathlib import Path
import os
import sys,json,time,shlex,hashlib
import httpx
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(R/'experiments/out/spider_walk')))/'recovery';REMOTE='/workspace/animagic_actionmesh';CASE=os.environ.get('ANIMAGIC_SPIDER_REMOTE_CASE','/tmp/animagic_spider_walk')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(P/n).write_text(json.dumps(x,indent=2)+'\n')
def retry(f):
 for i in range(12):
  try:return f()
  except (httpx.HTTPError,OSError,KeyError):
   if i==11:raise
   time.sleep(3)
def main(backend=None, *, borrowed=False):
 assert json.loads((P.parent/'source-review.json').read_text())['gpu_decision']=='proceed'
 pr=json.loads((P/'protocol.json').read_text());assert all(sha(R/n)==h for n,h in pr['frozen_inputs'].items())
 assert not (P/'remote-job.json').exists(),'Reconcile existing job instead of resubmitting'
 if borrowed and backend is None:raise ValueError('Borrowing requires an explicit lifecycle-owning backend')
 b=backend or RunPodBackend(Settings());pod=retry(b.require_running_portable_pod if borrowed else b.require_stopped_pod)
 pid=pod['id'];c=None;jid=None;started=time.time();recovered=set()
 try:
  if not borrowed:b.up(wait_setup=False)
  pid=b.state['pod_id'];c=b.client(ensure_setup=False)
  assert retry(c.health).get('gpu'),'No GPU available'
  assert not any(j.get('status')=='running' for j in retry(c.jobs))
  probe="from pathlib import Path;import shutil,json;p=Path('/tmp/predictor-adapter-write-probe');p.write_bytes(b'x'*(16*1024**2));p.unlink();free=shutil.disk_usage('/tmp').free;assert free>4*1024**3;print(json.dumps({'tmp_free_bytes':free}))"
  check=retry(lambda:c.exec(f'test -d {REMOTE}/source/pretrained_weights/TripoSG/vae && test ! -e {CASE}/run-record.json && {REMOTE}/venv/bin/python -c '+shlex.quote(probe),timeout=30))
  save('storage-preflight.json',check);assert check['rc']==0
  c.put(P/'input.tar.gz','/tmp/predictor-adapter-input.tar.gz')
  cmd=f'mkdir -p {CASE} && tar --no-same-owner --no-same-permissions -xzf /tmp/predictor-adapter-input.tar.gz -C {CASE} && cd {REMOTE}/source && timeout 2700 {REMOTE}/venv/bin/python {CASE}/worker.py'
  save('remote-job.json',dict(status='submitting',pod=pid,time=time.time(),command=cmd))
  jid=c.job(cmd,env={'ANIMAGIC_SPIDER_REMOTE_CASE':CASE,'HF_TOKEN':b.s.hf_token or '', 'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_XET':'1','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
  save('remote-job.json',dict(status='submitted',pod=pid,job=jid,start=time.time(),startup_seconds=time.time()-started,worker_timeout_seconds=2700,borrowed=borrowed))
  code="import json;from pathlib import Path;p=Path("+repr(CASE+'/run-record.json')+");r=json.loads(p.read_text()) if p.exists() else {'status':'starting'};print(json.dumps({**{k:r.get(k) for k in ['status','started','error','error_type']},'outputs':r.get('outputs',[])}))"
  deadline=time.time()+2800;last=None
  while time.time()<deadline:
   response=retry(lambda:c.exec(REMOTE+'/venv/bin/python -c '+shlex.quote(code),timeout=20));assert response['rc']==0
   progress=json.loads(response['stdout']);save('progress.json',progress)
   if progress['status']!=last:print('Worker:',progress['status'],flush=True);last=progress['status']
   for output in progress['outputs']:
    name=output['name']
    if name not in recovered:
     assert not Path(name).is_absolute() and '..' not in Path(name).parts
     local=P/name;retry(lambda:c.get(CASE+'/'+name,local));assert sha(local)==output['sha256'];recovered.add(name)
   if progress['status']=='awaiting_training_review':
    if not (P/'preflight-ready.json').exists():
     retry(lambda:c.get(CASE+'/preflight-manifest.json',P/'preflight-manifest.json'))
     pm=json.loads((P/'preflight-manifest.json').read_text())
     for n,h in pm.items():
      assert not Path(n).is_absolute() and '..' not in Path(n).parts
      if not (P/n).exists() or sha(P/n)!=h:retry(lambda:c.get(CASE+'/'+n,P/n))
      assert sha(P/n)==h
     save('preflight-ready.json',dict(time=time.time(),files=len(pm),protocol_sha256=sha(P/'protocol.json')))
     print('Paired-shape preflight ready for review',flush=True)
    if (P/'training-decision.json').exists() and not (P/'training-decision-sent.json').exists():
     d=json.loads((P/'training-decision.json').read_text());assert d['protocol_sha256']==sha(P/'protocol.json')
     c.put(P/'training-decision.json',CASE+'/training-decision.json');save('training-decision-sent.json',dict(time=time.time(),sha256=sha(P/'training-decision.json')))
   if progress['status']=='completed_needs_visual_review':break
   if progress['status']=='failed':raise RuntimeError(progress.get('error','worker failed'))
   js=retry(lambda:c.job_status(jid,tail=0))
   if js.get('rc') is not None and js['rc']!=0:raise RuntimeError('Worker exited '+str(js['rc']))
   if c.exec('test -d /proc/'+str(js['pid']),timeout=20)['rc']!=0:raise RuntimeError('Worker disappeared before completion')
   time.sleep(15)
  else:raise TimeoutError('Worker budget exceeded')
  retry(lambda:c.get(CASE+'/manifest.json',P/'manifest.json'));manifest=json.loads((P/'manifest.json').read_text())
  for name,digest in manifest.items():
   assert not Path(name).is_absolute() and '..' not in Path(name).parts
   local=P/name
   if not local.exists() or sha(local)!=digest:retry(lambda:c.get(CASE+'/'+name,local))
   assert sha(local)==digest
  save('output-recovery.json',dict(status='all_manifest_files_retrieved_and_hash_verified',files=len(manifest),incremental_meshes=len(recovered)));print('All results retrieved',flush=True)
 finally:
  pid=b.state.get('pod_id',pid)  # up() can replace a capacity-blocked portable pod.
  if c and jid:
   try:(P/'remote.log').write_text(c.job_status(jid,tail=150000)['log_tail'])
   except Exception:pass
   for name in ['run-record.json','failure-traceback.txt']:
    try:c.get(CASE+'/'+name,P/name)
    except Exception:pass
   if not (P/'output-recovery.json').exists():
    try:
     result=c.exec('tar -czf /tmp/predictor-adapter-recovery.tar.gz -C '+CASE+' .',timeout=120)
     if result['rc']==0:c.get('/tmp/predictor-adapter-recovery.tar.gz',P/'partial-recovery.tar.gz')
    except Exception:pass
  for i in range(0 if borrowed else 6):
   current=retry(b.find_pod)
   if current and current['desiredStatus']=='EXITED':break
   try:b.rp.stop_pod(pid)
   except Exception:pass
   time.sleep(5)
  current=retry(b.find_pod)
  if borrowed:
   save('gpu-lifecycle.json',dict(pod=pid,owner='enclosing_session',status='returned_to_owner',session_seconds=time.time()-started))
   save('gpu-stop.json',dict(pod=pid,status=current.get('desiredStatus') if current else 'missing',stop_deferred=True,owner='enclosing_session',session_seconds=time.time()-started))
   print('GPU returned to enclosing session; not stopped by this worker',flush=True)
  else:
   save('gpu-stop.json',dict(pod=pid,status=current.get('desiredStatus') if current else 'missing',session_seconds=time.time()-started));assert current and current['desiredStatus']=='EXITED';print('GPU stopped',flush=True)
if __name__=='__main__':main()
