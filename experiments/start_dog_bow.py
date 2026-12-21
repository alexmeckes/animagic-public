"""Prospective TypeSafe retrieval followed by one new dog play-bow source."""
from pathlib import Path
import sys,json,hashlib,shutil,time,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import fresh_dog_actionmesh as api
from experiments import typesafe_retrieval_pilot as retrieval
from dotenv import dotenv_values
import httpx
OUT=ROOT/'experiments/out/dog_actionmesh_bow';OLD=ROOT/'experiments/out/dog_actionmesh'
PROMPT='A single continuous full-body shot of this exact low-poly beagle performing one gentle natural PLAY BOW and returning to standing. Camera stays completely locked at the reference side three-quarter angle. The dog faces left throughout. Start balanced on all four paws for 0.5 seconds. Over the next 1.5 seconds the dog reaches both front paws a little forward along the floor, bends its front elbows, and lowers its chest toward the floor while keeping its hindquarters raised and its two hind paws planted. Hold this unmistakable playful bow for 0.7 seconds, then smoothly push through the front paws to lift its chest and return to the original balanced four-paw standing stance. Finish the return before the last second and hold the final stance still. Modest comfortable range, no extreme wrist folding. Keep each paw coherent, clearly separated and resting naturally flat during support. The dog does not jump, roll, spin, sit or lie fully down. Exactly four legs, same floppy ears, tail, face, proportions, geometric surfaces and original colors. Entire body and all four paws remain visible within generous image margins. Plain pale gray background, fixed soft lighting, no other objects, no camera movement, no zoom, no cuts, no morphing.'
QUERY='We are about to test a new play-bow then stand animation on the same dog: front elbows bend as the chest lowers, hindquarters remain high, then it rises. We will freeze the existing SkinTokens binding. Earlier paw blocks became firmer after stiffening their weights, but the neighboring wrist strip pinched on deep bends. Before any new video or recovered motion exists, which prior experiment should guide what deformation checks we keep visible? This is planning evidence, not an observed failure of the new action.'
def main():
 OUT.mkdir(exist_ok=True)
 if not (OUT/'protocol.json').exists():
  inputs=[OLD/'source-reference.png',OLD/'original-mesh.npz',OLD/'original-dog.glb',OLD/'skintokens/paw_binding/rig_data.npz',OLD/'skintokens/paw_binding/regions.npz']
  api.save(OUT/'protocol.json',dict(character='Existing beagle',action='One play bow then return to standing',path='AI video -> ActionMesh -> original dense surface -> frozen SkinTokens rig motion fit',budget='One video; at most one ActionMesh inference after source review. No new model, rig or weight repair.',prompt=PROMPT,source_endpoint=api.VIDEO,created=time.time(),rig='Original trot paw_binding correction; later jump-specific rigid patches not adopted',hashes={str(p.relative_to(ROOT)):api.sha(p) for p in inputs},checks=['Complete visible bow/return, final settle, no severe identity or limb failure','Review raw motion and first-pose registration before fitting','Keep paw centers, orientation, core and wrist-transition deformation separate','Dense and skeletal fidelity plus actual export parity; no automatic acceptance'],typesafe_role='Retrieve past evidence before outcomes exist; never authorizes GPU or acceptance'))
  for src,dst in [(inputs[0],OUT/'source-reference.png'),(inputs[1],OUT/'original-mesh.npz'),(inputs[2],OUT/'original-dog.glb'),(OLD/'target-landmarks.json',OUT/'target-landmarks.json')]:shutil.copyfile(src,dst)
  (OUT/'skeletal').mkdir(exist_ok=True);shutil.copyfile(inputs[3],OUT/'skeletal/rig_data.npz')
 advice=OUT/'typesafe-before-generation.json'
 if not advice.exists():
  data=json.loads(retrieval.FIXTURE.read_text());retrieval.verify(data)
  request,aliases,ranks=retrieval.prepare({'text':QUERY},retrieval.Search(data['cards']),True)
  receipt=dict(created=time.time(),stage='before_source_generation',query=QUERY,request=request,aliases=aliases,baseline_rankings=ranks,fixture_sha256=retrieval.sha(data),status='prepared',advisory_only=True)
  api.save(advice,receipt)
  key=os.environ.get('TYPESAFE_API_KEY') or dotenv_values(ROOT/'.env').get('TYPESAFE_API_KEY');assert key
  start=time.perf_counter()
  with httpx.Client(timeout=45) as client:
   res=client.post('https://api.typesafe.ai/v1/systemone',json=request,headers={'Authorization':f'Bearer {key}'})
  receipt['latency_seconds']=time.perf_counter()-start;receipt['http_status']=res.status_code
  if res.status_code==200:
   raw=res.json();answer=retrieval.validate(raw,request);receipt['response']=raw;cid=aliases.get(answer['choice']);receipt['selected_record']=cid;receipt['selected_source']=next((c['source'] for c in data['cards'] if c['id']==cid),None);receipt['status']='evaluated'
  else:receipt['status']='service_error'
  api.save(advice,receipt)
 print('Prospective advice:',json.loads(advice.read_text()).get('selected_source'),flush=True)
 api.OUT=OUT
 upload=json.loads((OLD/'source-upload.json').read_text());api.save(OUT/'source-upload.json',dict(url=upload['url'],sha256=api.sha(OUT/'source-reference.png'),reused_existing_upload=True))
 result=api.request(api.VIDEO,dict(start_image_url=upload['url'],prompt=PROMPT,duration='5',generate_audio=False),'video')
 api.download(result['video']['url'],OUT/'source.mp4');api.save(OUT/'video-provenance.json',dict(sha256=api.sha(OUT/'source.mp4'),reference_sha256=api.sha(OUT/'source-reference.png')))
 print('BOW_SOURCE_SAVED',flush=True)
if __name__=='__main__':main()
