"""One startup-only attempt on the existing pod; retain evidence and always stop."""
import json
from pathlib import Path
import shlex
import time
from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.stages.motion_quality import sha256

OUT = Path('experiments/out/skintokens_startup_lazy')
REMOTE = '/workspace/animagic/startup_benchmark_lazy'
SCRIPT = Path('animagic/remote/skintokens_bpy_start.py')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'attempt.json').exists():
        raise RuntimeError('This bounded startup attempt already has a receipt; inspect it before retrying')
    b = RunPodBackend(Settings(runpod_auto_start=False))
    p = b.find_pod()
    if p is None or p.get('desiredStatus') != 'EXITED':
        raise RuntimeError('Benchmark requires the existing stopped pod; do not interrupt active work')
    report = {'pod_id':p['id'], 'new_predictions':0, 'script_sha256':sha256(SCRIPT),
        'scope':'Stopped-pod resume through lazy Blender service readiness. No checkpoint load or prediction.',
        'status':'started'}
    receipt = OUT/'attempt.json'
    receipt.write_text(json.dumps(report,indent=2)+'\n')
    started = time.monotonic(); c = None; jid = None
    try:
        b.up(wait_setup=False,log=lambda s:print(s,flush=True))
        report['agent_ready_seconds'] = time.monotonic()-started
        c = b.client(ensure_setup=False)
        if not c.health()['markers'].get('.skintokens_done'):
            raise RuntimeError('Existing SkinTokens installation required')
        c.put(SCRIPT,REMOTE+'/start.py')
        jid = c.job('python3 '+shlex.quote(REMOTE+'/start.py')+' --timeout 900 --receipt '+shlex.quote(REMOTE+'/receipt.json'))
        report['job_id'] = jid
        c.wait_job(jid,timeout=990,log=lambda s:print(s,flush=True),label='Blender startup only')
        report['status'] = 'ready'
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        print(report['error'],flush=True)
    finally:
        try:
            if c is not None and jid is not None:
                job = c.job_status(jid,tail=200000)
                (OUT/'job.json').write_text(json.dumps(job,indent=2)+'\n')
                if c.exists(REMOTE+'/receipt.json'):
                    c.get(REMOTE+'/receipt.json',OUT/'service.json')
                    service = json.loads((OUT/'service.json').read_text())
                    if service.get('log'):
                        c.get(service['log'],OUT/'imports.log')
        finally:
            b.stop()
            final = b.find_pod()
            report.update(total_seconds=time.monotonic()-started,
                          pod_final_status=final.get('desiredStatus') if final else None)
            receipt.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__': main()
