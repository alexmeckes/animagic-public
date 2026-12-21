"""One hard source trial: same dog, low hurdle leap, landing and settle."""
from pathlib import Path
import sys,json,time,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import fresh_dog_actionmesh as api
from animagic.config import Settings
import fal_client
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_endframe';OLD=ROOT/'experiments/out/dog_actionmesh'
PROMPT='A single continuous locked-camera shot of this exact low-poly beagle jumping over the small blue hurdle. Full dog, all four paws, entire tail, floor and hurdle remain in frame throughout. The dog faces left, toward the blue bar. Start in the shown standing pose for half a second. Take two quick natural running steps toward the hurdle, compress the hind legs, and push off strongly. Leap forward OVER the low blue bar: all four paws visibly leave the floor together, forelegs fold under the chest and hindlegs tuck to clear the bar. A short natural ballistic arc with a clear airborne peak around the middle of the shot. The blue hurdle remains motionless and intact. Land on the far side, front paws first then hind paws, flex the legs to absorb the landing, take one short recovery step and settle into a balanced four-paw standing pose by four seconds. Hold that standing position for the final second; gentle natural tail movement is fine. Realistic energetic dog motion with controlled weight shifts, no slow motion, no hovering, no stretching of body proportions, no extra legs. Keep the same character shape, size, painted colors, ears and four legs. The camera and floor stay completely fixed: no tracking, zoom, cuts or viewpoint change. This is one jump and landing, not repeated jumping or a loop.'
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 assert (OUT/'source-reference.png').exists()
 for n in ['original-mesh.npz','original-dog.glb','target-landmarks.json','model-preflight.json']:
  if not (OUT/n).exists():shutil.copyfile(OLD/n,OUT/n)
 (OUT/'skeletal').mkdir(exist_ok=True)
 if not (OUT/'skeletal/rig_data.npz').exists():shutil.copyfile(OLD/'skintokens/paw_binding/rig_data.npz',OUT/'skeletal/rig_data.npz')
 inputs=[OUT/'source-end-reference.png',OUT/'source-reference.png',OLD/'original-mesh.npz',OLD/'original-dog.glb',OUT/'skeletal/rig_data.npz']
 if not (OUT/'protocol.json').exists():api.save(OUT/'protocol.json',dict(created=time.time(),character='Same beagle',action='Running low-hurdle leap, landing and settle',path='Novel-motion video reconstruction: Kling -> reviewed isolated dog frames -> ActionMesh -> dense original mesh -> unchanged SkinTokens rig',previous_rejected_source='dog_actionmesh_hurdle: failed forward crossing',changed_conditioning='Explicit last-frame image beyond hurdle; same start image, model and prompt',budget='One evidence-driven end-frame revision and at most one completed ActionMesh inference. Stop on identity loss, absent flight/landing, or inability to isolate dog; no quality sweep.',source_prompt=PROMPT,hashes={str(p.relative_to(ROOT)):api.sha(p) for p in inputs},source_requirements=dict(identity='Same dog; four limbs and full silhouette throughout',action='Approach, visible flight over obstacle, landing on far side',end='Stable standing location during final second; minor tail/ear movement explicitly permitted',visibility='Record near/far support separately; no inferred physical 3D contact from a single view',mask='Remove floor and blue hurdle; preserve dog pixels, original camera and native timing'),baseline='Bow-ground dense/rig solver and trot-corrected SkinTokens binding remain fixed; new action tests diagnostic generalization, not previous model-quality acceptance.',status='in_progress'))
 api.OUT=OUT;client=fal_client.SyncClient(key=Settings().fal_key);up=OUT/'source-upload.json'
 if up.exists():url=json.loads(up.read_text())['url']
 else:url=client.upload_file(str(OUT/'source-reference.png'));api.save(up,dict(url=url,sha256=api.sha(OUT/'source-reference.png')))
 endup=OUT/'source-end-upload.json'
 if endup.exists():endurl=json.loads(endup.read_text())['url']
 else:endurl=client.upload_file(str(OUT/'source-end-reference.png'));api.save(endup,dict(url=endurl,sha256=api.sha(OUT/'source-end-reference.png')))
 res=api.request(api.VIDEO,dict(start_image_url=url,end_image_url=endurl,prompt=PROMPT,duration='5',generate_audio=False),'video')
 api.download(res['video']['url'],OUT/'source.mp4');api.save(OUT/'video-provenance.json',dict(sha256=api.sha(OUT/'source.mp4'),reference_sha256=api.sha(OUT/'source-reference.png')));print('HURDLE_SOURCE_SAVED',flush=True)
if __name__=='__main__':main()
