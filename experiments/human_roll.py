"""Fresh roll source and unchanged bounded root postprocessing."""
from pathlib import Path
import argparse,hashlib,json,sys,time,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
OUT=ROOT/'experiments/out/sam_body4d/human-roll'
ENDPOINT='google/gemini-omni-flash/v1.1/image-to-video'
REFERENCE=ROOT/'experiments/out/sam_body4d/human-fall/source-frames/0000.jpg'
PROMPT='''A single quick FORWARD ROLL, then stand up. The man crouches, tucks his chin tight to his chest and somersaults continuously FORWARD toward screen RIGHT over his rounded upper back, then lower back, then buttocks. His feet go fully over his head and land on the floor farther to screen RIGHT than where his hands started. His head and hips complete the forward rotation; his back visibly rolls along the floor. He comes out of the roll into a squat and stands up, facing screen RIGHT. Begin upright for half a second, complete the roll smoothly within the next two seconds, rise to standing, then rest upright until the clip ends. This is one normal-speed elementary gymnastic floor roll. Never stop upside down: no headstand, no handstand, no balancing on the head, no reversing back to the starting crouch, no backwards roll. Keep the same man, realistic human anatomy and clothing. The full body stays inside the frame. Camera and background stay completely stationary throughout. No cuts or slow motion.'''
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,d):(OUT/name).write_text(json.dumps(d,indent=2)+'\n')
GROUNDED_PROMPT = """The man demonstrates one basic tucked forward somersault along the floor toward screen RIGHT, then stands. This is a low, compact gymnastic floor roll. He sinks into a deep squat, folds his chin against his chest and places his palms just ahead of his toes. Bending his elbows, he lowers his rounded shoulders directly onto the floor. His pelvis travels forward over his shoulders while BOTH knees stay tightly folded against his chest. His weight rolls smoothly across his rounded back: first shoulders, then the middle of his back, then his lower back and buttocks touch the floor in succession. Midway through, he is lying on his back with his tucked knees above his chest. Continuing the SAME forward momentum, both feet sweep down onto the floor to the RIGHT of his original hand placement. He arrives in a balanced squat facing RIGHT, rises and holds a relaxed upright stance. Squat during the first second, complete the continuous roll during seconds one to three, stand during seconds three to four, rest for the final two seconds. Preserve the reference man's appearance. One uninterrupted normal-speed wide shot, fixed camera and background, entire body and floor contacts visible throughout."""

def generate(variant='original'):
 global OUT, REFERENCE, ENDPOINT
 if variant == 'grounded':
  OUT=ROOT/'experiments/out/sam_body4d/human-roll-grounded-source'

 if variant in ('mat','kling','kling-wide'):
  OUT=ROOT/'experiments/out/sam_body4d/human-roll-mat-source'
  REFERENCE=OUT/'reference.png'
 if variant in ('kling','kling-wide'):
  OUT=ROOT/'experiments/out/sam_body4d/human-roll-kling-source'
  ENDPOINT='fal-ai/kling-video/v3/pro/image-to-video'
 if variant == 'kling-wide':
  OUT=ROOT/'experiments/out/sam_body4d/human-roll-kling-wide-source'
  REFERENCE=OUT/'reference.png'
 import fal_client,httpx
 OUT.mkdir(parents=True,exist_ok=True)
 protocol=dict(date='2026-09-15',action='one forward roll, crouch, stand, settled ending',target='Existing Salvage character',endpoint=ENDPOINT,api_docs='https://fal.ai/models/google/gemini-omni-flash/v1.1/image-to-video/api',arguments=dict(prompt=PROMPT,duration=6,aspect_ratio='16:9',resolution='720p'),reference_sha256=sha(REFERENCE),baseline_review_sha256=sha(ROOT/'experiments/out/salvage_sam_fall/workflow-review.json'),budget='One evidence-based revised six-second source after the rejected headstand; at most one full SAM GPU run if usable, 30-minute GPU cap. Stop if the action still fails; no source sweep or pose repair.',pipeline='Same clip camera, five-frame quadratic root filter, geometric Salvage mapping and separate target-floor bound.',source_gate='Inspect upright start, full forward inversion, crouch, stand, stable finish and identity/framing before GPU.',limits='Harder action changes source realization. Fixed camera is a generation prior, not exact calibration. Hold inversion/occluded-limb failure visible.')
 if variant == 'grounded':
  protocol['arguments']['prompt']=GROUNDED_PROMPT
  protocol['budget']='User requested a better prompting attempt after two rejected clips. One positive floor-contact sequence candidate; inspect before any GPU recovery.'
  protocol['hypothesis']='Earlier sources balance inverted and reverse. Replace negative acrobatic vocabulary and feet-over-head emphasis with positive low tucked motion and explicit shoulder/back/buttocks support progression. Same reference, endpoint, duration and downstream pipeline.'
  protocol['user_authorization']='2026-09-15: do better at prompting to get this going'
  protocol['source_gate']='Require an actual full forward roll, including back on floor with tucked legs, forward exit into squat, natural support transitions and stable upright finish. Do not accept an inverted kick or reverse.'
 if variant in ('mat','kling','kling-wide'):
  protocol['arguments']['prompt']="A gymnastics instructor performs ONE smooth forward roll along the blue mat toward screen RIGHT, then stands up. Starting from this crouch, he tucks his chin, pushes forward from his feet and immediately rolls over his rounded shoulders and back with his knees tightly tucked. His compact body tumbles all the way forward like a rolling ball, traveling about one body length to the right. The roll flows straight into a balanced squat on both feet; he then stands upright facing right, lowers his arms naturally and rests. Complete the roll in the first two seconds, stand over the next two seconds, remain still for the last two seconds. Natural real-time athletic movement. One continuous fixed wide side-view shot; keep the same man and gym, with his whole body visible."
  protocol['budget']='One changed visual-conditioning candidate after positive text-only prompt repeated the inverted-balance failure. No GPU unless source passes.'
  protocol['hypothesis']='Use a motion-ready low crouch on a gym mat with empty forward travel space and a concise familiar gymnastic action prompt. This changes image and prompt together, not an isolated wording ablation.'
  protocol['source_gate']='Require a complete forward roll over shoulders/back, forward travel, squat and stable stand. Preserve starting-crouch intent; do not require an upright opening. Review natural support and camera stability.'
  protocol['user_authorization']='2026-09-15: do better at prompting to get this going'
 if variant in ('kling','kling-wide'):
  protocol['api_docs']='https://fal.ai/models/fal-ai/kling-video/v3/pro/image-to-video/api'
  protocol['arguments']=dict(prompt=protocol['arguments']['prompt'],duration='6',generate_audio=False)
  protocol['budget']='One model-comparison source using same crouched frame, text and six-second duration after Gemini omitted the roll-to-squat transition. Review all action frames before GPU; no model sweep.'
  protocol['hypothesis']='Visual conditioning helped Gemini initiate the roll, but it cuts from inverted to squat in one frame. Test whether Kling 3 Pro produces continuous missing rotation with the same requested motion and image.'
 if variant == 'kling-wide':
  protocol['budget']='One wider-framing revision of the Kling source. Same prompt, endpoint and duration; inspect the complete roll and head/feet coverage before recovery.'
  protocol['hypothesis']='Prior Kling source completes roll but crops the standing head. Starting image pulls camera back so crouched actor occupies about 28 percent of height, reserving upright headroom. Image generation may vary appearance; recheck all motion.'
 if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
 else:save('protocol.json',protocol)
 client=fal_client.SyncClient(key=Settings().fal_key)
 if (OUT/'request.json').exists():
  receipt=json.loads((OUT/'request.json').read_text());assert receipt.get('request_id'),'Uncertain submission; no duplicate.';handle=client.get_handle(ENDPOINT,receipt['request_id'])
 else:
  receipt=dict(status='submitting',time=time.time());save('request.json',receipt)
  arguments=dict(protocol['arguments']);arguments['start_image_url' if variant in ('kling','kling-wide') else 'image_url']=client.upload_file(str(REFERENCE))
  handle=client.submit(ENDPOINT,arguments=arguments)
  receipt.update(status='submitted',request_id=handle.request_id);save('request.json',receipt)
 print('Submitted '+handle.request_id,flush=True)
 result=json.loads((OUT/'video-result.json').read_text()) if (OUT/'video-result.json').exists() else handle.get();save('video-result.json',result)
 if not (OUT/'input.mp4').exists():
  with httpx.stream('GET',result['video']['url'],follow_redirects=True,timeout=600) as response:
   response.raise_for_status()
   with (OUT/'input.partial').open('wb') as f:
    for chunk in response.iter_bytes():f.write(chunk)
  (OUT/'input.partial').replace(OUT/'input.mp4')
 receipt.update(status='complete',sha256=sha(OUT/'input.mp4'));save('request.json',receipt)
 import human_first_fall as source
 source.OUT=OUT;source.inspect_source()
 print('Source ready for review',flush=True)
def postprocess():
 import numpy as np
 from scipy.signal import savgol_filter
 target=OUT.with_name('human-roll-root');target.mkdir(exist_ok=True);folder=target/'output/raw/1';assert not folder.exists();folder.mkdir(parents=True)
 files=sorted((OUT/'output/raw/1').glob('*.npz'));meta=json.loads((OUT/'input.json').read_text());assert len(files)==meta['frames']
 raw=[dict(np.load(f)) for f in files];assert all(np.isfinite(v).all() for r in raw for v in r.values())
 C=np.stack([r['pred_cam_t'] for r in raw]);new=savgol_filter(C,5,2,axis=0,mode='interp').astype(C.dtype);shift=[]
 for i,r in enumerate(raw):
  d=dict(r);d['pred_cam_t']=new[i];k=r['pred_keypoints_3d']+new[i]
  projected=k[:,:2]/k[:,2:]*float(r['focal_length'])+[meta['width']/2,meta['height']/2]
  shift.append(np.linalg.norm(projected-r['pred_keypoints_2d'],axis=-1));d['pred_keypoints_2d']=projected.astype(r['pred_keypoints_2d'].dtype);np.savez_compressed(folder/f'{i:08d}.npz',**d)
 for name in ['input.mp4','input.json','source-review.json']:shutil.copy2(OUT/name,target/name)
 shutil.copy2(OUT/'output/faces.npy',target/'output/faces.npy')
 for name in ['source-frames','output/masks']:(target/name).symlink_to(OUT/name,target_is_directory=True)
 report=dict(source_sha256=sha(OUT/'input.mp4'),frames=len(raw),fps=meta['fps'],method='Same five-frame quadratic root-only filter as fall; all native poses preserved',translation_change_max=float(np.linalg.norm(new-C,axis=-1).max()),projected_shift_p95=float(np.percentile(shift,95)),projected_shift_max=float(np.max(shift)),limits='No pose correction, ground solve or smoothing parameter change. Review limits before transfer.')
 report['within_prior_displacement_bounds']=bool(report['translation_change_max']<=.03 and report['projected_shift_p95']<=3 and report['projected_shift_max']<=10)
 (target/'postprocess.json').write_text(json.dumps(report,indent=2)+'\n');(target/'raw-manifest.json').write_text(json.dumps({str(f.relative_to(target)):sha(f) for f in sorted(folder.glob('*.npz'))},indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['generate','postprocess']);p.add_argument('--source-variant',choices=['original','grounded','mat','kling','kling-wide'],default='original');a=p.parse_args()
 if a.stage=='generate':generate(a.source_variant)
 else:
  assert a.source_variant=='original','Postprocessing uses the reviewed canonical roll case'
  postprocess()
