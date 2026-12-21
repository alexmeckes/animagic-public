"""One known-pose H3 Max camera orbit, with persisted request recovery."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import httpx
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'experiments/out/h3_camera_control'
ENDPOINT='minimax/h3-max/camera-controls'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def prepare():
    OUT.mkdir(exist_ok=False)
    cmd=['/Applications/Blender.app/Contents/MacOS/Blender','-b','--factory-startup','--python',str(ROOT/'experiments/render_h3_camera_control.py')]
    with (OUT/'render.log').open('w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    im=Image.open(OUT/'truth/+000.png').convert('RGBA');bg=Image.new('RGBA',im.size,'white');bg.alpha_composite(im);bg.convert('RGB').save(OUT/'input.png')
    args=dict(prompt='The reference image is one frozen instant of a stylized character. Preserve the exact pose, including the raised boot, standing leg, bent knees, hands, head and clothing. Keep every body part fixed in world space throughout. Only the camera moves along the supplied trajectory. No walking, balancing, breathing, blinking, limb motion, deformation, cuts, zoom or added objects. Preserve the plain white background and original lighting. Return to the original view and exact pose at the end.',
        duration=5,resolution='768P',seed=19,prompt_expansion_mode='balanced',enable_safety_checker=True,
        camera_trajectory=[dict(time=t,azimuth=a,elevation=0,distance=1)for t,a in [(0,0),(.25,90),(.35,90),(.6,180),(.7,180),(1,0)]])
    save(OUT/'arguments.json',args)
    from animagic.config import Settings
    settings=Settings();assert settings.fal_key
    response=httpx.get('https://api.fal.ai/v1/models/pricing',params={'endpoint_id':ENDPOINT},headers={'Authorization':'Key '+settings.fal_key},timeout=30)
    save(OUT/'pricing.json',dict(http_status=response.status_code,data=response.json() if response.is_success else None,
        note='Endpoint price quote, not actual usage receipt; resolution multipliers/promotional billing may differ. One 5-second request authorized.'))
    paths=[ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb',ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz',
           ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz',Path(__file__),ROOT/'experiments/render_h3_camera_control.py',
           OUT/'input.png',OUT/'arguments.json',OUT/'known_pose.npz',OUT/'render_audit.json']
    save(OUT/'protocol.json',dict(path='Novel-motion reconstruction observation preflight; known static-pose control',
       endpoint=ENDPOINT,hypothesis='One generated orbit preserves the exact asymmetric pose and hidden-side anatomy closely enough to consider using generated angles as soft evidence.',
       hashes={str(p.relative_to(ROOT)):sha(p)for p in paths},budget='Exactly one 5-second fal generation, seed 19, 768P. No full fall run or retries to improve output.',
       baseline='Actual frozen left_step pose on unchanged conditioned SkinTokens character. 24 Blender yaw views at 15-degree spacing, same lens/elevation.',
       trajectory='0 to 90 degrees, hold; to 180 degrees, hold; back to 0. Azimuth zero is assumed relative to input. Camera sign/scale/elevation compliance is evaluated separately.',
       evidence='Known 3D joints, rig, weights, source and exact rendered hidden side.',
       unknown='Generated geometry and actual camera calibration. Requested angles are not measured extrinsics.',
       evaluation='Inspect raised-versus-standing leg identity, knees, both arms, torso/head, silhouette and return-to-source consistency. Measure silhouette against camera-bank matches; alignment is diagnostic, not proof of correct joints or hidden geometry.',
       acceptance='Technical generation alone cannot pass. Reject reconstruction use if pose changes or limb identities/geometry disagree; do not fit the fall on unverified generated views.',
       services='One fal H3 Max camera-controls call plus local Blender/review. No SkinTokens, MoCapAnything, RunPod, tracking, fitting or mesh changes.'))
    (OUT/'workflow-review.md').write_text('Known-pose camera-orbit benchmark on Salvage, supporting novel-motion reconstruction. Protocol freezes exact pose, mesh and inference. Source/generated-view/reconstruction decisions: needs_review. No animation export authorized or produced by this test.\n')
    print('Prepared one-call orbit benchmark',flush=True)


def verify():
    protocol=json.loads((OUT/'protocol.json').read_text())
    for p,h in protocol['hashes'].items():assert sha(ROOT/p)==h,p
    return protocol


def client():
    import fal_client
    from animagic.config import Settings
    settings=Settings();assert settings.fal_key
    os.environ['FAL_KEY']=settings.fal_key
    return fal_client


def submit():
    verify();assert not (OUT/'submission_started.json').exists(),'Submission already attempted; recover its request instead of resubmitting'
    fal=client();args=json.loads((OUT/'arguments.json').read_text());args['image_url']=fal.upload_file(str(OUT/'input.png'))
    save(OUT/'uploaded_input.json',dict(url=args['image_url'],sha256=sha(OUT/'input.png')))
    save(OUT/'submission_started.json',dict(started_unix=time.time(),endpoint=ENDPOINT))
    started=time.monotonic();handle=fal.submit(ENDPOINT,arguments=args)
    save(OUT/'request.json',dict(request_id=handle.request_id,endpoint=ENDPOINT,submitted_unix=time.time(),submit_seconds=time.monotonic()-started))
    print('Submitted one request:',handle.request_id,flush=True)


def collect():
    verify();fal=client();req=json.loads((OUT/'request.json').read_text())
    if (OUT/'generated.mp4').exists():print('Using saved output; no new generation');return
    status=fal.status(ENDPOINT,req['request_id'],with_logs=False);name=type(status).__name__
    save(OUT/'latest_status.json',dict(status=name,checked_unix=time.time(),request_id=req['request_id']))
    print('Status:',name,flush=True)
    if name!='Completed':return
    result=fal.result(ENDPOINT,req['request_id']);save(OUT/'result.json',result)
    with httpx.stream('GET',result['video']['url'],timeout=120,follow_redirects=True)as r:
        r.raise_for_status()
        with (OUT/'generated.download').open('wb')as f:
            for chunk in r.iter_bytes():f.write(chunk)
    (OUT/'generated.download').rename(OUT/'generated.mp4')
    save(OUT/'execution.json',dict(request_id=req['request_id'],generated_sha256=sha(OUT/'generated.mp4'),
        elapsed_since_submit_seconds=time.time()-req['submitted_unix'],provider_timings=result.get('timings'),
        note='Elapsed time includes delay between local polls/download; not an end-to-end latency benchmark.'))
    print('Saved generated orbit',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','submit','collect']);globals()[p.parse_args().stage]()
