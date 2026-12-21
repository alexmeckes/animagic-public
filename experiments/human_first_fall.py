"""One fresh human fall source, reviewed before SAM and before Salvage transfer."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from animagic.config import Settings

OUT=ROOT/'experiments/out/sam_body4d/human-fall'
ENDPOINT='google/gemini-omni-flash/v1.1/image-to-video'
REFERENCE=ROOT/'experiments/out/sam_body4d/human-fall-source-rejected/source-frames/0000.jpg'
PROMPT='''Animate this same realistic man at normal speed, with the camera completely stationary and the whole body visible. He faces screen RIGHT throughout. After a brief upright pause, he takes a step toward screen RIGHT, catches his trailing toe, and trips FORWARD toward screen RIGHT. His center of mass continues moving RIGHT as his chest tips forward past his feet. His hands reflexively reach ahead toward screen RIGHT and catch the floor first; his elbows bend and his chest and belly settle onto the floor behind his hands. His legs trail behind toward screen LEFT. He ends lying face down with his head at the RIGHT end of his body and his feet at the LEFT end. Stay resting on the floor for the last two seconds. This is a small everyday stumble with a quick gravity-driven fall, a little awkward but not acrobatic. No squatting or kneeling first, no turn, no direction reversal, no intentional push-up exercise, no jump or roll, no slow motion, no getting back up. Keep his human proportions, clothing and identity unchanged. Keep camera, background and all framing fixed.'''


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')


def generate():
    import fal_client,httpx
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(direction='AI video of ordinary human -> independent SAM body recovery -> review -> conditional Salvage transfer',target='Existing Salvage character; short natural step-and-fall, one-shot.',user_authorization='User accepted fresh human-first animation experiment; camera calibration ablation deferred.',hypothesis='A normally proportioned human source may be easier for SAM to recover than stylized Salvage video.',limits='New generated clip, clothes, camera and action realization also change. This is a practical route test, not a controlled proportions-only ablation. Camera instructions are generation priors, not calibrated intrinsics/extrinsics.',budget='One evidence-based revised six-second source after rejected direction reversal and kneel, then one SAM-Body4D inference if usable; at most 30 minutes on existing A100. No further regeneration sweep, pose patches, new rig or SkinTokens.',source_gate='Inspect whole source at native timing and dense frames for step, weight loss, catch, landing, stable ending, body identity and camera/framing. Stop GPU stage if source is unusable.',body_gate='Review all recovered frames in source-facing and orthogonal views. Missing frames, major depth/limb error, action mismatch or unstable ending reject target transfer. Numeric completion is not approval.',endpoint=ENDPOINT,api_docs='https://fal.ai/models/google/gemini-omni-flash/v1.1/image-to-video/api',arguments=dict(prompt=PROMPT,duration=6,aspect_ratio='16:9',resolution='720p'),reference_sha256=sha(REFERENCE),previous_source='human-fall-source-rejected/input.mp4',source_revision_reason='Keep same human/start; remove knees-first instruction and enforce forward travel through landing.',skintokens_ran=False,target_transfer_ran=False)
    f=OUT/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==protocol
    else:save(f,protocol)
    client=fal_client.SyncClient(key=Settings().fal_key)
    request=OUT/'request.json'
    if request.exists():
        data=json.loads(request.read_text());assert data.get('request_id'),'Uncertain submission; no automatic duplicate.'
        handle=client.get_handle(ENDPOINT,data['request_id'])
    else:
        data=dict(status='submitting',submitted=time.time(),protocol_sha256=sha(f));save(request,data)
        arguments=dict(protocol['arguments'],image_url=client.upload_file(str(REFERENCE)))
        handle=client.submit(ENDPOINT,arguments=arguments)
        data.update(status='submitted',request_id=handle.request_id);save(request,data)
    print('Video request '+handle.request_id,flush=True)
    result_file=OUT/'video-result.json'
    result=json.loads(result_file.read_text()) if result_file.exists() else handle.get()
    save(result_file,result)
    video=OUT/'input.mp4'
    if not video.exists():
        with httpx.stream('GET',result['video']['url'],follow_redirects=True,timeout=600) as response:
            response.raise_for_status()
            with (OUT/'input.partial').open('wb') as stream:
                for chunk in response.iter_bytes():stream.write(chunk)
        (OUT/'input.partial').replace(video)
    data.update(status='completed',video_sha256=sha(video));save(request,data)
    print('Saved '+str(video),flush=True)


def inspect_source():
    import cv2,numpy as np
    from PIL import Image,ImageDraw
    cap=cv2.VideoCapture(str(OUT/'input.mp4'));fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
    while True:
        ok,bgr=cap.read()
        if not ok:break
        frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    cap.release();assert frames
    folder=OUT/'source-frames';folder.mkdir(exist_ok=True)
    for i,frame in enumerate(frames):Image.fromarray(frame).save(folder/f'{i:04d}.jpg',quality=94)
    selected=np.linspace(0,len(frames)-1,24).round().astype(int)
    sheet=Image.new('RGB',(1280,6*204),(240,240,244));draw=ImageDraw.Draw(sheet)
    for n,i in enumerate(selected):
        x=(n%4)*320;y=(n//4)*204
        sheet.paste(Image.fromarray(frames[i]).resize((320,180)),(x,y));draw.text((x+5,y+184),f'{i/fps:.2f}s / frame {i}',fill='black')
    sheet.save(OUT/'source-sheet.jpg',quality=95)
    save(OUT/'source-media.json',dict(sha256=sha(OUT/'input.mp4'),frames=len(frames),fps=fps,width=frames[0].shape[1],height=frames[0].shape[0],duration=len(frames)/fps,review_samples=selected.tolist()))
    print(json.dumps(json.loads((OUT/'source-media.json').read_text())),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['generate','inspect']);args=parser.parse_args()
    generate() if args.stage=='generate' else inspect_source()
