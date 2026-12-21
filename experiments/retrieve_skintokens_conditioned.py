"""Retrieve a completed prediction after an export failure; never submit a job."""
import json, time
from pathlib import Path
import httpx
from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.stages.motion_quality import sha256

OUT=Path('experiments/out/salvage_skintokens_conditioned')
REMOTE='/workspace/animagic/skintokens_salvage_conditioned'

def main():
    b=RunPodBackend(Settings(runpod_auto_start=False)); started=time.monotonic()
    try:
        if b.find_pod() is None: raise RuntimeError('Existing pod missing')
        b.up(wait_setup=False,log=lambda x:print(x,flush=True));c=b.client(ensure_setup=False)
        files=['environment.json','raw_prediction.pt','prediction_raw.npz','conditioned_input.npz','conditioning_tokens.npz','conditioning.json','transform_config.json','prediction_started.json','raw_native.glb']
        for name in files:
            for attempt in range(6):
                try: c.get(REMOTE+'/'+name,OUT/name);break
                except (httpx.HTTPError,OSError):
                    if attempt==5:raise
                    time.sleep(3)
            print('Retrieved',name,flush=True)
        evidence=json.loads((OUT/'conditioning.json').read_text())
        if not evidence['output_preserves_conditioning']:raise RuntimeError('Saved conditioning verification failed')
        (OUT/'prediction_complete.json').write_text(json.dumps({'status':'prediction_complete_upstream_transfer_failed','new_predictions':0,'retrieval_seconds':time.monotonic()-started,'artifacts':{n:sha256(OUT/n) for n in files}},indent=2)+'\n')
    finally:
        b.stop();pod=b.find_pod();state=pod.get('desiredStatus') if pod else None
        (OUT/'retrieval_pod_final.json').write_text(json.dumps({'status':state})+'\n');print('GPU final status',state,flush=True)

if __name__=='__main__':main()
