"""One spatial guidance trial with retrieval and guaranteed GPU stop."""
from pathlib import Path
import sys,json,time,shlex,hashlib
import httpx
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
P=R/'experiments/out/dog_turn_hop_spatial_guidance';REMOTE='/workspace/animagic_actionmesh';CASE='/tmp/animagic_turn_hop_spatial_guidance'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(P/n).write_text(json.dumps(x,indent=2)+'\n')
def retry(f):
 for i in range(12):
  try:return f()
  except (httpx.HTTPError,OSError,KeyError):
   if i==11:raise
   time.sleep(3)
def main():
 pr=json.loads((P/'protocol.json').read_text());assert all(sha(R/n)==h for n,h in pr['frozen_inputs'].items())
 assert not (P/'remote-job.json').exists(),'Reconcile existing job instead of resubmitting'
 b=RunPodBackend(Settings());pod=retry(b.find_pod);assert pod and pod['id']=='9863e71m70hkst' and pod['desiredStatus']=='EXITED'
 pid=pod['id'];c=None;jid=None;started=time.time();recovered=set()
 try:
  b.up(wait_setup=False);c=b.client(ensure_setup=False)
  assert not any(j.get('status')=='running' for j in retry(c.jobs))
  probe="from pathlib import Path;import shutil,json;p=Path('/tmp/spatial-guidance-write-probe');p.write_bytes(b'x'*(16*1024**2));p.unlink();free=shutil.disk_usage('/tmp').free;assert free>4*1024**3;print(json.dumps({'tmp_free_bytes':free}))"
  check=c.exec(f'test -d {REMOTE}/source/pretrained_weights/TripoSG/vae && test ! -e {CASE}/run-record.json && {REMOTE}/venv/bin/python -c '+shlex.quote(probe),timeout=30)
  save('storage-preflight.json',check);assert check['rc']==0
  c.put(P/'input.tar.gz','/tmp/spatial-guidance-input.tar.gz')
  cmd=f'mkdir -p {CASE} && tar --no-same-owner --no-same-permissions -xzf /tmp/spatial-guidance-input.tar.gz -C {CASE} && cd {REMOTE}/source && timeout 2400 {REMOTE}/venv/bin/python {CASE}/worker.py'
  save('remote-job.json',dict(status='submitting',pod=pid,time=time.time(),command=cmd))
  jid=c.job(cmd,env={'HF_TOKEN':b.s.hf_token or '', 'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_XET':'1','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
  save('remote-job.json',dict(status='submitted',pod=pid,job=jid,start=time.time(),startup_seconds=time.time()-started,worker_timeout_seconds=2400))
  code="import json;from pathlib import Path;p=Path("+repr(CASE+'/run-record.json')+");r=json.loads(p.read_text()) if p.exists() else {'status':'starting'};print(json.dumps({**{k:r.get(k) for k in ['status','started','error','error_type']},'frames':[{'frame':f['frame'],'sha256':f['sha256']} for f in r.get('frames',[])]}))"
  deadline=time.time()+2500;last=None
  while time.time()<deadline:
   response=retry(lambda:c.exec(REMOTE+'/venv/bin/python -c '+shlex.quote(code),timeout=20));assert response['rc']==0
   progress=json.loads(response['stdout']);save('progress.json',progress)
   if progress['status']!=last:print('Worker:',progress['status'],flush=True);last=progress['status']
   for frame in progress['frames']:
    i=frame['frame']
    if i not in recovered:
     local=P/f'independent/{i:04d}.npz';retry(lambda:c.get(CASE+f'/independent/{i:04d}.npz',local));assert sha(local)==frame['sha256'];recovered.add(i)
   if progress['status']=='awaiting_shape_review':
    if not (P/'shape-review-ready.json').exists():
     retry(lambda:c.get(CASE+'/shape-manifest.json',P/'shape-manifest.json'))
     sm=json.loads((P/'shape-manifest.json').read_text())
     for name,digest in sm.items():
      assert not Path(name).is_absolute() and '..' not in Path(name).parts
      if not (P/name).exists() or sha(P/name)!=digest:retry(lambda:c.get(CASE+'/'+name,P/name))
      assert sha(P/name)==digest
     save('shape-review-ready.json',dict(time=time.time(),files=len(sm),protocol_sha256=sha(P/'protocol.json')))
     print('Shape artifacts ready for local review',flush=True)
    if (P/'tracking-decision.json').exists() and not (P/'tracking-decision-sent.json').exists():
     decision=json.loads((P/'tracking-decision.json').read_text());assert decision['protocol_sha256']==sha(P/'protocol.json')
     c.put(P/'tracking-decision.json',CASE+'/tracking-decision.json');save('tracking-decision-sent.json',dict(time=time.time(),sha256=sha(P/'tracking-decision.json')))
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
  save('output-recovery.json',dict(status='all_manifest_files_retrieved_and_hash_verified',files=len(manifest),incremental_frames=len(recovered)));print('All results retrieved',flush=True)
 finally:
  if c and jid:
   try:(P/'remote.log').write_text(c.job_status(jid,tail=150000)['log_tail'])
   except Exception:pass
   for name in ['run-record.json','spatial-control.json','stage2-control.json','gradient-controls.json','heldout-field.json','optimization-history.json','failure-traceback.txt']:
    try:c.get(CASE+'/'+name,P/name)
    except Exception:pass
   if not (P/'output-recovery.json').exists():
    try:
     result=c.exec('tar -czf /tmp/spatial-guidance-recovery.tar.gz -C '+CASE+' .',timeout=120)
     if result['rc']==0:c.get('/tmp/spatial-guidance-recovery.tar.gz',P/'partial-recovery.tar.gz')
    except Exception:pass
  for i in range(6):
   current=retry(b.find_pod)
   if current and current['desiredStatus']=='EXITED':break
   try:b.rp.stop_pod(pid)
   except Exception:pass
   time.sleep(5)
  current=retry(b.find_pod);save('gpu-stop.json',dict(pod=pid,status=current.get('desiredStatus') if current else 'missing',session_seconds=time.time()-started));assert current and current['desiredStatus']=='EXITED';print('GPU stopped',flush=True)
if __name__=='__main__':main()
