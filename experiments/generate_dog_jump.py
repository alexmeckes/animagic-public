"""One new jump video, with the dog asset and corrected SkinTokens rig frozen."""
from pathlib import Path
import sys,json,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import fresh_dog_actionmesh as api
import fal_client
from animagic.config import Settings
OUT=ROOT/'experiments/out/dog_actionmesh_jump';OLD=ROOT/'experiments/out/dog_actionmesh';OUT.mkdir(exist_ok=True);api.OUT=OUT
PROMPT='One continuous full-body shot of this exact low-poly beagle dog performing ONE enthusiastic but natural small jump and landing. Locked camera at this same side three-quarter angle, dog faces the same direction throughout, generous empty margin above and around all four paws. Start in the reference balanced four-paw standing stance for half a second. The dog bends its legs to crouch, pushes off with the hind legs, and hops upward and only slightly forward. All four paws visibly leave the ground. During the short airborne phase the front paws fold naturally under its chest and the hind legs tuck. It extends its front paws before landing, front paws touch down followed closely by the hind paws, legs bend to absorb the landing, then it settles into a balanced standing pose and holds still for the final second. Complete takeoff and landing well before the clip ends. Clear modest body lift, realistic gravity, no floating, no flipping, no twisting, no additional jump. Preserve exactly four legs, floppy ears, tail, body proportions, face, geometric low-poly surfaces and original colors. Plain uniform pale gray setting, fixed soft lighting. No camera motion, no cuts, no zoom, no change in view or character identity.'
source=OLD/'source-reference.png';target=OUT/'source-reference.png'
if not target.exists():shutil.copyfile(source,target)
protocol=dict(date='2026-09-16',character='Same generated beagle',action='One crouch, jump, airborne tuck, landing and settle',path='New AI video -> ActionMesh -> dense original surface -> motion fit to unchanged corrected SkinTokens dog rig',budget='One video generation, one ActionMesh inference only after source review. No new model, SkinTokens prediction or weight changes.',source_prompt=PROMPT,video_endpoint=api.VIDEO,frames=31,time_sampling='31 samples across full five-second source including final landing/settle; effective rate near6fps. Retain exact source timestamps.',rig_policy='Freeze the user-endorsed dog paw-binding correction, skeleton and anatomical regions. No action-specific weight editing.',acceptance=['Source shows one coherent jump with all four paws off ground, landing and final stable pose','Reject severe raw surface collapse before fitting original character','Evaluate the saved rig on a new action without per-action skin changes','Separate motion fidelity, surface strain, landing/support and native export checks'],hashes={str(p.relative_to(ROOT)):api.sha(p) for p in [source,OLD/'original-mesh.npz',OLD/'original-dog.glb',OLD/'skintokens/paw_binding/rig_data.npz',OLD/'skintokens/paw_binding/regions.npz']})
pp=OUT/'protocol.json'
if pp.exists():assert json.loads(pp.read_text())==protocol
else:api.save(pp,protocol)
client=fal_client.SyncClient(key=Settings().fal_key);up=OUT/'source-upload.json'
if up.exists():url=json.loads(up.read_text())['url']
else:url=client.upload_file(str(target));api.save(up,dict(url=url,sha256=api.sha(target)))
result=api.request(api.VIDEO,dict(start_image_url=url,prompt=PROMPT,duration='5',generate_audio=False),'video');api.download(result['video']['url'],OUT/'source.mp4');api.save(OUT/'video-provenance.json',dict(source_sha256=api.sha(OUT/'source.mp4'),reference_sha256=api.sha(target)));print('JUMP_VIDEO_SAVED',flush=True)
