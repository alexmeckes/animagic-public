"""Fresh boar repeatability test; reconcile saved requests instead of resubmitting."""
from pathlib import Path
import sys, argparse, json, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import fresh_dog_actionmesh as api
from animagic.config import Settings
import fal_client
P=ROOT/'experiments/out/boar_walk';ASSET=ROOT/'assets/gen/boar_walk/boar.glb'
MODEL_PROMPT='A charming low-poly wild boar game character. Stocky warm rust-brown faceted body, large wedge-shaped head, broad beige snout, two short ivory tusks, small pointed ears and black eyes. Exactly four sturdy articulated legs of moderate length, distinct knees and hocks, dark charcoal cloven hooves. Four separate legs in a symmetric neutral standing stance, large visible gaps between all legs and belly, all four hooves planted flat at the same height. Short simple raised tail, no curled tail touching the body. Clean flat polygon facets and solid painted colors, no individual hairs, no fur strands, no accessories. Recognizable boar anatomy, not a humanoid. Whole standalone textured 3D animal, no ground, no pedestal, no scenery.'
MOTION_PROMPT='One continuous five-second shot of this exact low-poly boar walking steadily in place from the first frame. A relaxed deliberate FOUR-BEAT WALK, each hoof lifts, swings forward, plants firmly, then pushes back; four distinct legs stay separate with consistent lengths and joints. Repeated complete strides at a steady moderate cadence. The heavy torso has gentle weight shifts and a small natural rhythmic bob; the head stays comfortably forward, the short tail follows subtly. Preserve the rust-brown facets, beige snout, ivory tusks and dark hooves. Locked elevated three-quarter SIDE camera at the supplied angle, boar facing the same direction throughout, full body and all hooves within the frame with ample margins. Remain centered on a flat floor. Plain neutral background, fixed lighting. No running, hopping, turning, pauses, camera movement, zoom, extra limbs, foot morphing, crossed legs, cuts, or exaggerated bouncing.'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['model','video']);args=parser.parse_args()
    P.mkdir(parents=True,exist_ok=True);api.OUT=P
    if not (P/'protocol.json').exists():
        api.save(P/'protocol.json',dict(started_unix=time.time(),character='Fresh low-poly boar',action='Steady walk; reusable in-place loop',
            path='AI video -> reviewed nonhuman recovery -> original-mesh SkinTokens rig -> automatic fit -> bounded agent finishing -> actual Blender/GLB/Godot review',
            model_endpoint=api.MODEL,model_prompt=MODEL_PROMPT,video_endpoint=api.VIDEO,video_prompt=MOTION_PROMPT,
            budget=dict(model_generations=1,source_videos=1,skintokens_predictions=1,raw_actionmesh_runs=1,finishing_passes=1,targeted_followups=1),
            early_gates=['Four distinct limbs and hoof surfaces','Source action/anatomy/camera review before GPU recovery','Rig mapping and difficult poses before full fit'],
            final_dimensions=['Body rhythm','Knee bend stability','Foot planting and floor','Inter-leg/torso overlap','Skin strain','Loop seam','Actual engine parity and rendered playback'],
            measurement='Retain untouched automatic candidate and final assisted candidate; record elapsed time, requests, GPU time, corrections and available cost evidence.',
            limits='One fresh case; not universal generalization. Do not silently replace a failed recovery with authored motion or attribute agent edits to automatic recovery.',status='in_progress'))
    if args.stage=='model':
        assert len(MODEL_PROMPT)<=1024
        result=api.request(api.MODEL,dict(prompt=MODEL_PROMPT,face_count=40000,generate_type='LowPoly',polygon_type='triangle',enable_pbr=False),'model')
        api.download(result['model_glb']['url'],ASSET)
        api.save(P/'model-provenance.json',dict(asset=str(ASSET.relative_to(ROOT)),sha256=api.sha(ASSET),bytes=ASSET.stat().st_size,completed_unix=time.time()))
        print('BOAR_MODEL_SAVED',flush=True)
    else:
        assert json.loads((P/'model-review.json').read_text())['video_decision']=='proceed'
        ref=P/'source-reference.png';upload=P/'source-upload.json';client=fal_client.SyncClient(key=Settings().fal_key)
        if upload.exists():url=json.loads(upload.read_text())['url']
        else:url=client.upload_file(str(ref));api.save(upload,dict(url=url,sha256=api.sha(ref)))
        result=api.request(api.VIDEO,dict(start_image_url=url,prompt=MOTION_PROMPT,duration='5',generate_audio=False),'video')
        api.download(result['video']['url'],P/'source.mp4')
        api.save(P/'video-provenance.json',dict(sha256=api.sha(P/'source.mp4'),reference_sha256=api.sha(ref),completed_unix=time.time()))
        print('BOAR_VIDEO_SAVED',flush=True)
if __name__=='__main__':main()
