"""Bounded calibration GPU session, with evidence retrieval and mandatory stop."""
from pathlib import Path
import hashlib
import json
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend

OUT = ROOT/'experiments/out/sam_calibration'
REMOTE = '/workspace/animagic_sam_body4d'
PYTHON = '/tmp/animagic-sam-body4d-runtime/venv/bin/python'


def save(name, data):
    (OUT/name).write_text(json.dumps(data,indent=2)+'\n')


def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    for path,digest in protocol['hashes'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    assert not (OUT/'gpu-session.json').exists(), 'Preserve the previous session'
    backend=RunPodBackend(Settings())
    pod=backend.find_pod()
    assert pod and pod['id']=='9863e71m70hkst' and pod['desiredStatus']=='EXITED'
    started=time.time()
    prior=json.loads((OUT/'bootstrap-failed/gpu-stop.json').read_text())['elapsed_seconds'] if (OUT/'bootstrap-failed/gpu-stop.json').exists() else 0
    budget=2700-prior
    save('gpu-session.json',dict(pod_id=pod['id'],started=started,budget_seconds=budget))
    try:
        backend.up(wait_setup=False)
        client=backend.client(ensure_setup=False)
        env=dict(HF_HOME=REMOTE+'/hf_cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYOPENGL_PLATFORM='egl',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8')

        def job(name, command):
            assert time.time()-started<budget,'GPU budget exhausted'
            jid=client.job(command,cwd=REMOTE+'/source',env=env)
            save(name+'-job.json',dict(id=jid,submitted=time.time()))
            print(name+': submitted '+jid,flush=True)
            last_report=0
            while True:
                status=client.job_status(jid,tail=4000)
                save(name+'-status.json',status)
                if time.time()-last_report>45:
                    lines=status.get('log_tail','').strip().splitlines()
                    print(name+': '+status['status']+' '+(lines[-1][-180:] if lines else ''),flush=True)
                    last_report=time.time()
                if status['status'] in ('done','failed','unknown'):
                    assert status['status']=='done' and status.get('rc',0)==0, name+' failed; see saved log'
                    return
                assert time.time()-started<budget,'GPU budget exhausted; stopping session'
                time.sleep(10)

        client.put(ROOT/'experiments/run_sam_body4d_gpu.py',REMOTE+'/run_calibration_gpu.py')
        client.put(ROOT/'experiments/bootstrap_sam_body4d_runtime.sh',REMOTE+'/bootstrap_sam_body4d_runtime.sh')
        job('runtime-stage','bash '+REMOTE+'/bootstrap_sam_body4d_runtime.sh')
        job('runtime-smoke',PYTHON+' '+REMOTE+'/smoke_sam_body4d_gpu.py')
        client.get(REMOTE+'/runtime-smoke.json',OUT/'runtime-smoke.json')
        for label in ['standing','reaching','prone']:
            case='calibration-'+label
            for name in ['input.json','input.mp4']:
                client.put(OUT/label/name,REMOTE+'/cases/'+case+'/'+name)
            job(label,PYTHON+' '+REMOTE+'/run_calibration_gpu.py '+case)
            job(label+'-pack','tar -C '+REMOTE+'/cases/'+case+' -czf '+REMOTE+'/'+case+'-results.tar.gz output')
            archive=OUT/label/'results.tar.gz'
            client.get(REMOTE+'/'+case+'-results.tar.gz',archive)
            with tarfile.open(archive) as tar:
                tar.extractall(OUT/label,filter='data')
            print(label+': retrieved',flush=True)
        save('complete.json',dict(status='inference_complete_needs_review',elapsed_seconds=time.time()-started))
    except Exception as exc:
        save('error.json',dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        backend.stop()
        stopped=backend.rp.get_pod(pod['id'])
        save('gpu-stop.json',dict(pod_id=pod['id'],desiredStatus=stopped.get('desiredStatus'),elapsed_seconds=time.time()-started))
        print('GPU stopped: '+str(stopped.get('desiredStatus')),flush=True)


if __name__=='__main__':
    main()
