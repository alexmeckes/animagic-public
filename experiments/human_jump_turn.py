"""One new jump/half-turn source, reviewed before full SAM inference."""
from pathlib import Path
import sys,json,time,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.config import Settings
import human_first_fall
OUT=ROOT/'experiments/out/sam_body4d/human-jump-turn';REFERENCE=ROOT/'experiments/out/sam_body4d/human-roll/source-frames/0144.jpg'
ENDPOINT='fal-ai/kling-video/v3/pro/image-to-video'
PROMPT='''The man performs ONE small athletic jump with a half-turn, landing on both feet facing the opposite direction. He begins standing still facing screen RIGHT for one second. He bends his knees and swings his arms, then pushes off with BOTH feet together. During the brief airborne hop he rotates his entire body exactly 180 degrees around the upright vertical axis, turning through a view of his chest toward the camera. Both shoes are visibly clear of the mat during the turn. He lands near the same spot facing screen LEFT, absorbs the landing with bent knees, straightens, lowers his arms and stands quietly facing LEFT for the last two seconds. The turn happens in the air as one natural quick jumping movement, not as a separate pivot on the floor. Ordinary realistic human jump height and gravity, real-time athletic motion. Preserve the same man, outfit, blue mat and gym. One continuous completely stationary wide shot, with the entire body, shoes, floor contact and ample headroom visible throughout.'''
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2)+'\n')
def main():
 global OUT,PROMPT
 import fal_client,httpx
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument("--stick-landing",action="store_true");args=parser.parse_args()
 if args.stick_landing:
  OUT=OUT.with_name("human-jump-turn-stick-source")
  PROMPT="The same man demonstrates a single small jump half-turn and STICKS THE LANDING. After a brief pause facing screen RIGHT, he dips his knees and jumps from both feet, turns halfway around in the air through facing the camera, and lands facing screen LEFT. He absorbs the landing with his knees, then straightens and rests with his arms hanging naturally. Once he lands, BOTH FEET STAY PLANTED on the mat for the entire remainder of the video. Finish the single jump within the first two seconds and remain standing still for the final two seconds. Natural quick athletic hop, ordinary gravity, one continuous motion. Same man and outfit. Completely stationary wide camera, same gym and blue mat, full head and feet visible throughout."
 OUT.mkdir(parents=True,exist_ok=True)
 protocol=dict(action='Standing jump, airborne 180-degree turn, two-foot landing, upright steady finish',path='Novel-motion human AI video -> full clip-camera SAM -> reviewed position stage -> unchanged Salvage geometric transfer',endpoint=ENDPOINT,api_docs='https://fal.ai/models/fal-ai/kling-video/v3/pro/image-to-video/api',arguments=dict(prompt=PROMPT,duration='4' if args.stick_landing else '6',generate_audio=False),reference_sha256=sha(REFERENCE),baseline_preview_sha256=sha(ROOT/'experiments/out/salvage_sam_roll_end_bounded/comparison.mp4'),rig_sha256=sha(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb'),budget='One source candidate and at most one full SAM recovery, 30-minute GPU session cap. Review first output before repairs; no prompt or solver sweep.',source_gate=['Full-body framing and fixed background','Two-foot takeoff and a visible airborne interval','Continuous approximately 180-degree upright turn in the air','Landing facing opposite direction, natural weight absorption and stable ending'],position_policy='Freeze existing solver settings. Do not apply continuous floor support during flight. Review flight interval before solving; record action-phase validity explicitly. Raw recovery is preserved. No learned pose change or ending filter before first-output review.',limits=['New reference is the previous human source ending, not a newly modelled character.','Source camera and contact geometry are inferred, not calibrated.','The current phase settings are reviewed per case; not a fully automatic generalization claim.'])
 if args.stick_landing:
  protocol['budget']='One evidence-based four-second revision after extra spinning jump. No further source sweep; one full GPU run only if source qualifies.'
  protocol['hypothesis']='The six-second source filled the action with an extra jump. Shorter duration and explicit planted-feet finish may produce a single airborne turn with stable landing.'
  protocol['rejected_source_sha256']=sha(ROOT/'experiments/out/sam_body4d/human-jump-turn-source-rejected/input.mp4')
 if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
 else:save('protocol.json',protocol);shutil.copy2(REFERENCE,OUT/'reference.jpg')
 c=fal_client.SyncClient(key=Settings().fal_key)
 if (OUT/'request.json').exists() and json.loads((OUT/'request.json').read_text()).get('status') not in ('upload_failed_before_submission','rejected_before_queue'):
  rec=json.loads((OUT/'request.json').read_text());assert rec.get('request_id'),'Uncertain prior submission; do not duplicate';h=c.get_handle(ENDPOINT,rec['request_id'])
 else:
  save('request.json',dict(status='submitting',time=time.time()));arguments=dict(protocol['arguments']);arguments['start_image_url']='data:image/jpeg;base64,'+__import__('base64').b64encode(REFERENCE.read_bytes()).decode()
  try:h=c.submit(ENDPOINT,arguments=arguments)
  except fal_client.client.FalClientHTTPError as exc:
   if 'Exhausted balance' in str(exc):save('request.json',dict(status='rejected_before_queue',reason='Fal account balance exhausted',generation_job_created=False))
   raise
  rec=dict(status='submitted',request_id=h.request_id);save('request.json',rec)
 print('Source submitted: '+h.request_id,flush=True)
 result=json.loads((OUT/'video-result.json').read_text()) if (OUT/'video-result.json').exists() else h.get();save('video-result.json',result)
 if not (OUT/'input.mp4').exists():
  with httpx.stream('GET',result['video']['url'],follow_redirects=True,timeout=600) as response:
   response.raise_for_status()
   with (OUT/'input.partial').open('wb') as f:
    for chunk in response.iter_bytes():f.write(chunk)
  (OUT/'input.partial').replace(OUT/'input.mp4')
 rec.update(status='complete',sha256=sha(OUT/'input.mp4'));save('request.json',rec)
 human_first_fall.OUT=OUT;human_first_fall.inspect_source()
if __name__=='__main__':main()
