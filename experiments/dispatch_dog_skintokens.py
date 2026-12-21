"""One unconditioned SkinTokens dog prediction in the cached runtime; always stop GPU."""
from pathlib import Path
import sys,json,time,hashlib,shlex
import httpx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
OUT=ROOT/'experiments/out/dog_actionmesh/skintokens';REMOTE='/workspace/animagic/skintokens_dog_dense';OUT.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def retry_read(fn):
 for attempt in range(8):
  try:return fn()
  except (httpx.HTTPError,OSError):
   if attempt==7:raise
   time.sleep(3)
def main():
 source=ROOT/'experiments/out/dog_actionmesh/original-dog.glb';worker=ROOT/'experiments/remote_dog_skintokens.py'
 assert not (OUT/'job.json').exists(),'Reconcile existing submission; never resample implicitly'
 save('protocol.json',dict(date='2026-09-16',source=str(source.relative_to(ROOT)),source_sha256=sha(source),script_sha256=sha(worker),seed=20260916,prediction_count=1,use_skeleton=False,use_postprocess=False,variants=['raw_native','raw_transfer'],purpose='Generate skeleton AND skin using SkinTokens, then fit that binding to frozen dense dog motion locally.',supersedes='Landmark/Blender-heat diagnostic binding is set aside at user request; not used as conditioning.'))
 b=RunPodBackend(Settings());pod=b.find_pod();assert pod and pod['desiredStatus']=='EXITED','Expected stopped dedicated pod';c=None;jid=None
 try:
  start=time.time();b.up(wait_setup=False);c=b.client(ensure_setup=False)
  assert not any(j.get('status')=='running' for j in retry_read(c.jobs)),'Another active job'
  assert retry_read(c.health)['markers'].get('.skintokens_done'),'Cached SkinTokens missing'
  assert not retry_read(lambda:c.exists(REMOTE+'/prediction_started.json')),'Existing prediction marker; reconcile'
  c.put(source,REMOTE+'/input.glb');c.put(worker,REMOTE+'/run.py')
  startup=b.bpy_start_command(c,REMOTE+'/startup.json',legacy_attempts=300)
  cmd='cd /workspace/SkinTokens && export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 && '+startup+' && timeout 2400 /workspace/venvs/skintokens/bin/python -u '+shlex.quote(REMOTE+'/run.py')
  jid=c.job(cmd,env={'ANIMAGIC_ABLATION_OUT':REMOTE,'ANIMAGIC_ABLATION_SEED':'20260916','HF_HUB_OFFLINE':'1'});save('job.json',dict(id=jid,pod=pod['id'],startup_seconds=time.time()-start,start=time.time()))
  c.wait_job(jid,timeout=3000,poll=15,log=lambda x:print(x,flush=True),label='Dog SkinTokens')
 finally:
  if c and jid:
   try:
    st=c.job_status(jid,tail=100000);save('last_job_status.json',st);(OUT/'remote.log').write_text(st['log_tail'])
   except Exception as e:print('Status retrieval',type(e).__name__,flush=True)
   for n in ['environment.json','result.json','prediction_started.json','raw_prediction.pt','prediction_raw.npz','raw_native.glb','raw_transfer.glb','startup.json']:
    try:
     if c.exists(REMOTE+'/'+n):c.get(REMOTE+'/'+n,OUT/n)
    except Exception as e:print('Retrieve',n,type(e).__name__,flush=True)
  b.stop();p=b.find_pod();save('gpu-stop.json',dict(status=p.get('desiredStatus') if p else 'missing',time=time.time()));print('GPU stopped',flush=True)
 if not (OUT/'result.json').exists() or not json.loads((OUT/'result.json').read_text()).get('complete'):raise RuntimeError('Incomplete prediction; inspect saved artifacts')
 save('complete.json',dict(artifacts={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.npz','.glb','.pt']},seconds=time.time()-start))
if __name__=='__main__':main()
