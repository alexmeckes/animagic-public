"""Fresh dog/trot trial. Recover queue IDs and completed stages; no quality retries."""
from pathlib import Path
import sys,json,time,hashlib,argparse
import fal_client,httpx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
OUT=ROOT/'experiments/out/dog_actionmesh';ASSET=ROOT/'assets/gen/dog_actionmesh/dog.glb'
MODEL='fal-ai/hunyuan3d-v3/text-to-3d';VIDEO='fal-ai/kling-video/v3/pro/image-to-video'
PROMPT='A stylized low-poly beagle dog game character. Warm chestnut brown back, cream muzzle and chest, four cream paws, dark brown floppy ears, black nose, short smooth painted coat. Athletic medium-length legs, compact torso, a medium-length gently raised straight tail. Full body standing evenly on four clearly separate legs in a relaxed neutral stance, all four paws visible and flat. Clean geometric silhouette, simple shapes, expressive friendly face. Single standalone textured 3D animal, no collar, no accessories, no pedestal, no ground mesh.'
MOTION='Locked-off side-view camera, entire dog including ears, tail and all four paws visible with generous margin. The same stylized beagle begins trotting immediately and performs a steady brisk quadruped trot in place for the full five seconds. Natural diagonal leg pairs alternate: front left with rear right, then front right with rear left. Clear paw lift, forward swing, flat placement and backward push; small rhythmic body bounce. The dog remains centered, facing the same direction, head level and relaxed, tail gently follows the rhythm. Consistent proportions, colors and exactly four legs throughout. Plain uniform background, fixed lighting, no camera movement, no turning, no sitting, no tricks, no cuts. Smooth repeated strides at even cadence.'
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def request(endpoint,args,stem):
 client=fal_client.SyncClient(key=Settings().fal_key);path=OUT/f'{stem}-request.json';resultpath=OUT/f'{stem}-result.json'
 if resultpath.exists():return json.loads(resultpath.read_text())
 if path.exists():
  rec=json.loads(path.read_text());assert rec.get('request_id'),'Submission outcome uncertain; recover rather than resubmit';assert rec['arguments']==args;handle=client.get_handle(endpoint,rec['request_id'])
 else:
  rec=dict(endpoint=endpoint,arguments=args,status='submitting',started=time.time());save(path,rec);handle=client.submit(endpoint,arguments=args);rec.update(request_id=handle.request_id,status='submitted');save(path,rec)
 print(stem,'request saved',flush=True);result=handle.get();save(resultpath,result);return result

def download(url,path):
 if path.exists():return
 with httpx.stream('GET',url,timeout=300,follow_redirects=True) as r:
  r.raise_for_status();path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial')
  with tmp.open('wb') as f:
   for chunk in r.iter_bytes():f.write(chunk)
  tmp.replace(path)
def main():
 stage=argparse.ArgumentParser();stage.add_argument('stage',choices=['model','video']);args=stage.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 if not (OUT/'protocol.json').exists():save(OUT/'protocol.json',dict(date='2026-09-16',character='New low-poly beagle dog',action='Brisk in-place trot',path='Novel-motion video reconstruction: Hunyuan model -> rendered original -> Kling video -> ActionMesh -> dense original-mesh transfer -> measured optional paw correction',budget='One fresh model, one successful source video, one default ActionMesh inference. Stop on invalid source or severe upstream failure; no blind regeneration or tuning sweep.',model_endpoint=MODEL,model_prompt=PROMPT,video_endpoint=VIDEO,video_prompt=MOTION,actionmesh=dict(seed=44,frames=31,fps=8,stage0_steps=100,stage1_steps=30),dense_policy='Freeze raccoon patch64/dataweight0.25/short-edge policy after scale normalization. New anatomical registration is required and recorded separately; no reused raccoon phase labels.',review_gates=['Original has four separate paws, coherent silhouette, texture and mesh','Source depicts sustained trot, no camera/identity failure; inspect before GPU','Review raw ActionMesh two sides before original-mesh transfer','Preserve original UV/material; report paw motion and local deformation separately','Export native-pose parity; loop/contact acceptance separate'],status='in_progress',original_asset=str(ASSET.relative_to(ROOT))))
 if args.stage=='model':
  res=request(MODEL,dict(prompt=PROMPT,face_count=40000,generate_type='Normal',enable_pbr=False),'model');download(res['model_glb']['url'],ASSET);save(OUT/'model-provenance.json',dict(asset=str(ASSET.relative_to(ROOT)),sha256=sha(ASSET),bytes=ASSET.stat().st_size));print('MODEL_SAVED',flush=True)
 else:
  image=OUT/'source-reference.png';assert image.exists();client=fal_client.SyncClient(key=Settings().fal_key);upload=OUT/'source-upload.json'
  if upload.exists():url=json.loads(upload.read_text())['url']
  else:url=client.upload_file(str(image));save(upload,dict(url=url,sha256=sha(image)))
  res=request(VIDEO,dict(start_image_url=url,prompt=MOTION,duration='5',generate_audio=False),'video');download(res['video']['url'],OUT/'source.mp4');save(OUT/'video-provenance.json',dict(sha256=sha(OUT/'source.mp4'),reference_sha256=sha(image)));print('VIDEO_SAVED',flush=True)
if __name__=='__main__':main()
