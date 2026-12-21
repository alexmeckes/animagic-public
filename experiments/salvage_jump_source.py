"""One resumable fal jump reference; never resubmit an uncertain request."""
from pathlib import Path
import json,sys,hashlib
import fal_client,httpx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
OUT=ROOT/'experiments/out/salvage_jump'
IMAGE=ROOT/'experiments/out/salvage_collapse_fall/wide_default/0000.png'
ENDPOINT='google/gemini-omni-flash/v1.1/image-to-video'
PROMPT=('Locked-off camera, single continuous full-body shot of this exact stocky stylized deckhand on the same floor. '
'He performs ONE small two-foot vertical jump in place at natural real-time speed. First he bends both knees and hips '
'into a short anticipation crouch, swinging his arms slightly back. He pushes off with BOTH boots together and swings '
'his arms forward; both feet visibly leave the ground in a brief low arc, about one boot-height high. '
'He lands on BOTH feet in the same place, absorbs the landing by bending his knees, then straightens and stands still '
'for the last second. Complete crouch, takeoff and landing within the first three seconds. '
'Keep his cap, face, clothes, hands and body proportions consistent. Hands stay loosely relaxed and wrists align '
'with forearms. Keep his whole body and both boots in frame throughout. No camera movement, cut, extra jump, '
'walking, spinning, falling, hands touching the floor, slow motion, floating, or stretching.')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 OUT.mkdir(parents=True,exist_ok=True);s=Settings();client=fal_client.SyncClient(key=s.fal_key);path=OUT/'request.json'
 if path.exists():
  d=json.loads(path.read_text());assert d['prompt']==PROMPT and d['image_sha256']==sha(IMAGE)
  assert d.get('request_id'),'Uncertain submission: retrieve ID before retrying'
  handle=client.get_handle(ENDPOINT,d['request_id'])
 else:
  u=client.upload_file(str(IMAGE));d=dict(endpoint=ENDPOINT,prompt=PROMPT,image=str(IMAGE.relative_to(ROOT)),image_sha256=sha(IMAGE),status='submitting',budget='One5second720p video; no automatic regeneration')
  save(path,d);handle=client.submit(ENDPOINT,arguments=dict(prompt=PROMPT,image_url=u,duration=5,aspect_ratio='16:9',resolution='720p'))
  d.update(request_id=handle.request_id,status='submitted');save(path,d)
 print('Request',d['request_id'],flush=True)
 rp=OUT/'video-result.json';result=json.loads(rp.read_text())if rp.exists()else handle.get();save(rp,result)
 video=OUT/'reference.mp4'
 if not video.exists():
  with httpx.stream('GET',result['video']['url'],follow_redirects=True,timeout=600)as response:
   response.raise_for_status()
   with (OUT/'reference.partial').open('wb')as f:
    for chunk in response.iter_bytes():f.write(chunk)
  (OUT/'reference.partial').replace(video)
 d.update(status='completed',video_sha256=sha(video));save(path,d);print('Saved reference',flush=True)
if __name__=='__main__':main()
