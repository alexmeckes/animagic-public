"""Run reviewed suite cases sequentially in one bounded GPU session."""
from pathlib import Path
import argparse,json,sys,time,tarfile,hashlib,uuid,shlex,httpx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
BASE=ROOT/'experiments/out/sam_body4d';REMOTE='/workspace/animagic_sam_body4d';PYTHON='/tmp/animagic-sam-body4d-runtime/venv/bin/python'
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('actions',nargs='+',choices=['walk','run','jump','use']);a=p.parse_args();assert len(a.actions)==len(set(a.actions));suite=BASE/'game-suite-session';suite.mkdir(exist_ok=True);assert not (suite/'session.json').exists(),'Preserve previous session; no implicit rerun.'
 cases=['human-suite-'+x for x in a.actions]
 for case in cases:
  d=BASE/case;review=json.loads((d/'source-review.json').read_text());assert review['proceed_to_diagnostic_recovery'] and review['sha256']==sha(d/'input.mp4');assert json.loads((d/'input.json').read_text())['sha256']==review['sha256'];assert not (d/'gpu-session.json').exists()
 backend=RunPodBackend(Settings());pod=backend.find_pod();assert pod and pod['id']=='9863e71m70hkst' and pod['desiredStatus']=='EXITED';start=time.time();budget=1800*len(cases)
 save(suite/'session.json',dict(pod_id=pod['id'],cases=cases,start=start,budget_seconds=budget,policy='One bootstrap/smoke, sequential per-case full workers; each worker reloads models. Stop pod in finally. One inference per reviewed source.'))
 scripts=['run_sam_body4d_gpu.py','bootstrap_sam_body4d_runtime.sh','smoke_sam_body4d_gpu.py'];executed=suite/'executed';executed.mkdir(exist_ok=True)
 for name in scripts:(executed/name).write_bytes((ROOT/'experiments'/name).read_bytes())
 try:
  backend.up(wait_setup=False);client=backend.client(ensure_setup=False);env=dict(HF_HOME=REMOTE+'/hf_cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYOPENGL_PLATFORM='egl',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8')
  def job(folder,name,cmd,deadline):
   token='suite-'+uuid.uuid4().hex
   cmd='flock -n /tmp/'+token+'.lock bash -lc '+shlex.quote(cmd)+' # '+token
   save(folder/(name+'-submission.json'),dict(token=token,command=cmd,state='submitting'))
   for attempt in range(3):
    try:
     jid=client.job(cmd,cwd=REMOTE+'/source',env=env);break
    except httpx.HTTPError:
     # Reconcile uncertain POST with successful readback before retrying; a
     # token-specific process lock also prevents duplicate concurrent work.
     matches=None
     for check in range(6):
      time.sleep(5)
      try:matches=[j for j in client.jobs() if token in j.get('cmd','')]
      except httpx.HTTPError:continue
      if matches:break
     if matches:
      assert len(matches)==1,'Ambiguous duplicate jobs';jid=matches[0]['id'];break
     if matches is None or attempt==2:raise
   save(folder/(name+'-job.json'),dict(id=jid,submitted=time.time(),token=token));print(name+': submitted '+jid,flush=True);last=0;failures=0
   while True:
    assert time.time()<deadline and time.time()-start<budget,'GPU session budget reached'
    try:status=client.job_status(jid,tail=3000);failures=0
    except Exception:
     failures+=1
     if failures>=12:raise
     time.sleep(10);continue
    save(folder/(name+'-status.json'),status)
    if time.time()-last>45:
     lines=status.get('log_tail','').strip().splitlines();print(name+': '+status['status']+' '+(lines[-1][-150:] if lines else ''),flush=True);last=time.time()
    if status['status'] in ['done','failed','unknown']:
     assert status['status']=='done' and status.get('rc',0)==0,name+' failed; inspect saved status'
     return
    time.sleep(10)
  for name in scripts:client.put(executed/name,REMOTE+'/suite-'+name)
  job(suite,'bootstrap','bash '+REMOTE+'/suite-bootstrap_sam_body4d_runtime.sh',start+1800)
  job(suite,'smoke',PYTHON+' '+REMOTE+'/suite-smoke_sam_body4d_gpu.py',start+1800)
  client.get(REMOTE+'/runtime-smoke.json',suite/'runtime-smoke.json');client.get(REMOTE+'/config.yaml',executed/'config.yaml')
  for case in cases:
   d=BASE/case;case_start=time.time();save(d/'gpu-session.json',dict(pod_id=pod['id'],started=case_start,budget_seconds=1800,shared_bootstrap_session=str(suite.relative_to(ROOT)),worker_sha256=sha(executed/scripts[0]),source_review_sha256=sha(d/'source-review.json')))
   for name in ['input.mp4','input.json']:client.put(d/name,REMOTE+'/cases/'+case+'/'+name)
   job(d,case+'-inference',PYTHON+' '+REMOTE+'/suite-run_sam_body4d_gpu.py '+case+' --camera-mode clip',case_start+1800)
   job(d,case+'-pack','tar -C '+REMOTE+'/cases/'+case+' -czf '+REMOTE+'/'+case+'-results.tar.gz output',case_start+1800)
   archive=d/'results.tar.gz';client.get(REMOTE+'/'+case+'-results.tar.gz',archive)
   with tarfile.open(archive) as tar:tar.extractall(d,filter='data')
   save(d/'retrieved.json',dict(status='retrieved_needs_motion_review',elapsed_seconds=time.time()-case_start));print(case+': retrieved',flush=True)
 except Exception as exc:save(suite/'error.json',dict(type=type(exc).__name__,message=str(exc)));raise
 finally:
  backend.stop();stopped=backend.rp.get_pod(pod['id']);save(suite/'gpu-stop.json',dict(pod_id=pod['id'],status=stopped.get('desiredStatus'),elapsed_seconds=time.time()-start));print('GPU stopped: '+str(stopped.get('desiredStatus')),flush=True)
if __name__=='__main__':main()
