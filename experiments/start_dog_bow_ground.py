"""One source revision after the observed airborne-hind-feet failure; no blind retry."""
from pathlib import Path
import sys,json,time,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import fresh_dog_actionmesh as api
from animagic.config import Settings
import fal_client
OUT=ROOT/'experiments/out/dog_actionmesh_bow_ground';OLD=ROOT/'experiments/out/dog_actionmesh';PREV=ROOT/'experiments/out/dog_actionmesh_bow'
PROMPT='This exact low-poly beagle stands on the solid gray floor shown in the reference. A locked-off full-body camera shows one SHALLOW gentle play-bow stretch followed by standing. Both back paws stay pressed flat on the SAME TWO SPOTS ON THE FLOOR for the entire shot, bearing the rear body weight. The back legs stay almost straight; hindquarters remain at their original height and NEVER rise. The dog only bends its front elbows a little, lowering its chest halfway toward the floor while reaching its front paws slightly forward on the floor. It never lifts the hind paws. Start still for half a second. Slowly lower the chest over 1.5 seconds, hold the shallow stretch for half a second, then gently straighten the front legs and return to the starting stance by 4 seconds. Stay standing motionless for the last second. Small comfortable movement, not a deep bow, not a handstand, no hop, no crouching of the back legs, no lying down. Visible persistent contact shadows beneath all grounded paws. Keep the same four legs, low-poly body, materials, ears, face and tail. Keep all four paws and the complete tail/head in frame. No turning, camera movement, cuts, zoom, body distortion or floating. The floor, lighting and background stay perfectly still.'
def main():
 assert json.loads((PREV/'source-review.json').read_text())['gpu_decision']=='stop'
 assert (OUT/'source-reference.png').exists()
 for n in ['original-mesh.npz','original-dog.glb','target-landmarks.json','model-preflight.json']:
  if not (OUT/n).exists():shutil.copyfile(OLD/n,OUT/n)
 (OUT/'skeletal').mkdir(exist_ok=True);shutil.copyfile(OLD/'skintokens/paw_binding/rig_data.npz',OUT/'skeletal/rig_data.npz')
 inputs=[OUT/'source-reference.png',OLD/'original-mesh.npz',OLD/'original-dog.glb',OLD/'skintokens/paw_binding/rig_data.npz',PREV/'source-review.json']
 if not (OUT/'protocol.json').exists():api.save(OUT/'protocol.json',dict(created=time.time(),character='Same beagle',action='Shallow play bow then stand',path='One revised source -> one ActionMesh inference if valid -> dense transfer -> unchanged SkinTokens rig',reason='First source lifted hind feet; stop before GPU. Changed conditioning: visible rendered floor/contact shadows, shallower range, explicit fixed hind support.',budget='One revised video. At most one GPU motion run after source review; preserve both source attempts. No new model, rig or weights.',source_prompt=PROMPT,hashes={str(p.relative_to(ROOT)):api.sha(p) for p in inputs},typesafe_pre_generation_record=str((PREV/'typesafe-before-generation.json').relative_to(ROOT)),checks=['Review all selected source frames for support, identity, completed action and margins','Raw motion before transfer; source comparison before blaming skin','Separate paw-core and wrist-transition strain from tracking','Native exported mesh parity; no engine or contact acceptance inferred']))
 api.OUT=OUT;client=fal_client.SyncClient(key=Settings().fal_key);up=OUT/'source-upload.json'
 if up.exists():url=json.loads(up.read_text())['url']
 else:url=client.upload_file(str(OUT/'source-reference.png'));api.save(up,dict(url=url,sha256=api.sha(OUT/'source-reference.png')))
 res=api.request(api.VIDEO,dict(start_image_url=url,prompt=PROMPT,duration='5',generate_audio=False),'video');api.download(res['video']['url'],OUT/'source.mp4');api.save(OUT/'video-provenance.json',dict(sha256=api.sha(OUT/'source.mp4'),reference_sha256=api.sha(OUT/'source-reference.png')));print('GROUNDED_BOW_SOURCE_SAVED',flush=True)
if __name__=='__main__':main()
