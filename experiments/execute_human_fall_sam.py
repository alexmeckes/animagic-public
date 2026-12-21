"""One source-reviewed human fall, full SAM route, preserved output, stopped pod."""
from pathlib import Path
import argparse,hashlib,json,sys,tarfile,time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
OUT=ROOT/'experiments/out/sam_body4d/human-fall'
REMOTE='/workspace/animagic_sam_body4d'
PYTHON='/tmp/animagic-sam-body4d-runtime/venv/bin/python'


def save(name,data):(OUT/name).write_text(json.dumps(data,indent=2)+'\n')


def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=['human-fall','human-fall-camera','human-roll','human-jump-turn'],default='human-fall');args=parser.parse_args()
    case=args.case;OUT=ROOT/'experiments/out/sam_body4d'/case
    digest=hashlib.sha256((OUT/'input.mp4').read_bytes()).hexdigest()
    review=json.loads((OUT/'source-review.json').read_text())
    assert review['sha256']==digest and review['proceed_to_diagnostic_recovery']
    assert json.loads((OUT/'input.json').read_text())['sha256']==digest
    assert not (OUT/'gpu-session.json').exists(),'Preserve earlier session; no implicit retry.'
    backend=RunPodBackend(Settings());pod=backend.find_pod()
    assert pod and pod['id']=='9863e71m70hkst' and pod['desiredStatus']=='EXITED'
    start=time.time();save('gpu-session.json',dict(pod_id=pod['id'],started=start,budget_seconds=1800))
    scripts=['run_sam_body4d_gpu.py','bootstrap_sam_body4d_runtime.sh','smoke_sam_body4d_gpu.py']
    executed=OUT/'executed';executed.mkdir(exist_ok=True)
    for name in scripts:(executed/name).write_bytes((ROOT/'experiments'/name).read_bytes())
    camera_mode='batch' if case=='human-fall' else 'clip'
    save('execution.json',dict(worker_sha256=hashlib.sha256((executed/scripts[0]).read_bytes()).hexdigest(),camera_mode=camera_mode,body_inference='Same SAM3/Diffusion-VAS/SAM3DBody/MoGe2 settings; clip mode passes one first-frame camera estimate across batches. No supplied pose.',source_review_sha256=hashlib.sha256((OUT/'source-review.json').read_bytes()).hexdigest()))
    try:
        backend.up(wait_setup=False);client=backend.client(ensure_setup=False)
        env=dict(HF_HOME=REMOTE+'/hf_cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYOPENGL_PLATFORM='egl',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8')
        def job(name,cmd):
            assert time.time()-start<1800
            jid=client.job(cmd,cwd=REMOTE+'/source',env=env);save(name+'-job.json',dict(id=jid,submitted=time.time()));print(name+': submitted '+jid,flush=True)
            last=0;failures=0
            while True:
                assert time.time()-start<1800,'Session budget reached'
                try:status=client.job_status(jid,tail=4000);failures=0
                except Exception:
                    failures+=1
                    if failures>=3:raise
                    time.sleep(10);continue
                save(name+'-status.json',status)
                if time.time()-last>45:
                    lines=status.get('log_tail','').strip().splitlines();print(name+': '+status['status']+' '+(lines[-1][-150:] if lines else ''),flush=True);last=time.time()
                if status['status'] in ['done','failed','unknown']:
                    assert status['status']=='done' and status.get('rc',0)==0,name+' failed: inspect saved status'
                    break
                time.sleep(10)
        for name in scripts:client.put(executed/name,REMOTE+'/human-'+name)
        job('bootstrap','bash '+REMOTE+'/human-bootstrap_sam_body4d_runtime.sh')
        job('smoke',PYTHON+' '+REMOTE+'/human-smoke_sam_body4d_gpu.py')
        client.get(REMOTE+'/runtime-smoke.json',OUT/'runtime-smoke.json');client.get(REMOTE+'/config.yaml',OUT/'executed/config.yaml')
        for name in ['input.mp4','input.json']:client.put(OUT/name,REMOTE+'/cases/'+case+'/'+name)
        job('inference',PYTHON+' '+REMOTE+'/human-run_sam_body4d_gpu.py '+case+' --camera-mode '+camera_mode)
        job('pack','tar -C '+REMOTE+'/cases/'+case+' -czf '+REMOTE+'/'+case+'-results.tar.gz output')
        archive=OUT/'results.tar.gz';client.get(REMOTE+'/'+case+'-results.tar.gz',archive)
        with tarfile.open(archive) as tar:tar.extractall(OUT,filter='data')
        save('retrieved.json',dict(status='retrieved_needs_motion_review',elapsed_seconds=time.time()-start))
    except Exception as exc:
        save('session-error.json',dict(type=type(exc).__name__,message=str(exc)));raise
    finally:
        backend.stop();stopped=backend.rp.get_pod(pod['id']);save('gpu-stop.json',dict(pod_id=pod['id'],status=stopped.get('desiredStatus'),elapsed_seconds=time.time()-start));print('GPU stopped: '+str(stopped.get('desiredStatus')),flush=True)


if __name__=='__main__':main()
