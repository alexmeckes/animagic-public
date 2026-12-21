"""Resumable, one-source-per-action game-suite generation and source inspection.

No GPU dispatch occurs here. Each source requires its own hash-bound review.
"""
from pathlib import Path
import argparse,base64,json,sys,time,hashlib,mimetypes
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.config import Settings
import human_first_fall
PROFILE=ROOT/'profiles/suites/salvage-game-actions.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['walk','run','jump','use']);p.add_argument('--inspect',action='store_true');a=p.parse_args();suite=json.loads(PROFILE.read_text());cfg=suite['actions'][a.action];out=ROOT/'experiments/out/sam_body4d'/cfg['case'];out.mkdir(parents=True,exist_ok=True)
 if a.inspect:
  human_first_fall.OUT=out;human_first_fall.inspect_source();return
 import fal_client,httpx
 reference=ROOT/cfg.get('reference',suite['reference']);protocol=dict(suite=suite['id'],action=a.action,case=cfg['case'],endpoint=suite['endpoint'],arguments=dict(prompt=cfg['prompt']+' '+suite['common_source_prompt'],duration=cfg['duration'],generate_audio=False),reference_sha256=sha(reference),rig_sha256=sha(ROOT/suite['rig']),source_gate=cfg['source_gate'],delivery_gate=cfg['delivery_gate'],budget=suite['budget'],gpu_started=False)
 if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==protocol,'Prior protocol differs; preserve it.'
 else:save(out/'protocol.json',protocol);(out/('reference'+reference.suffix)).write_bytes(reference.read_bytes())
 client=fal_client.SyncClient(key=Settings().fal_key)
 if (out/'request.json').exists():
  receipt=json.loads((out/'request.json').read_text());assert receipt.get('request_id'),'Previous submission failed or is uncertain; inspect receipt before any explicit retry.';handle=client.get_handle(suite['endpoint'],receipt['request_id'])
 else:
  receipt=dict(status='submitting',time=time.time(),protocol_sha256=sha(out/'protocol.json'));save(out/'request.json',receipt)
  arguments={**protocol['arguments'],'start_image_url':'data:'+mimetypes.guess_type(reference.name)[0]+';base64,'+base64.b64encode(reference.read_bytes()).decode()}
  try:handle=client.submit(suite['endpoint'],arguments=arguments)
  except fal_client.client.FalClientHTTPError as exc:
   msg=str(exc)
   if 'Exhausted balance' in msg:
    receipt.update(status='rejected_before_queue',reason='Fal account balance exhausted',generation_job_created=False);save(out/'request.json',receipt);print('BLOCKED: Fal account balance exhausted; no generation job created.',flush=True);return
   receipt.update(status='failed_or_uncertain',error_type=type(exc).__name__);save(out/'request.json',receipt);raise
  receipt.update(status='submitted',request_id=handle.request_id);save(out/'request.json',receipt)
 print('Submitted '+a.action+': '+receipt['request_id'],flush=True)
 result=json.loads((out/'video-result.json').read_text()) if (out/'video-result.json').exists() else handle.get();save(out/'video-result.json',result)
 if not (out/'input.mp4').exists():
  with httpx.stream('GET',result['video']['url'],follow_redirects=True,timeout=600) as response:
   response.raise_for_status()
   with (out/'input.partial').open('wb') as f:
    for chunk in response.iter_bytes():f.write(chunk)
  (out/'input.partial').replace(out/'input.mp4')
 receipt.update(status='complete',video_sha256=sha(out/'input.mp4'));save(out/'request.json',receipt);human_first_fall.OUT=out;human_first_fall.inspect_source()
if __name__=='__main__':main()
