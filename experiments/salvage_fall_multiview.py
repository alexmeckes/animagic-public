"""One bounded SV4D trial on the saved Salvage fall; no production changes."""
import argparse
import json
import signal
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from animagic.config import Settings
from experiments.salvage_goofy_fall_rdmesh import ExistingPod, POD, VIDEO, NEUTRAL, sha, dump

OUT = Path('experiments/out/salvage_fall_multiview')
REF = 'e8cd657656fa5d61688191730d0e03242bf4ed44'


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'protocol.json').exists():
        p=json.loads((OUT/'protocol.json').read_text())
        for path,h in p['hashes'].items():assert sha(path)==h,path
        return
    cap=cv2.VideoCapture(str(VIDEO));frames=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        frames.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
    cap.release();assert len(frames)==120
    indices=np.rint(np.linspace(0,119,41)).astype(int);fps=41/5
    input_path=OUT/'input.mp4'
    pipe=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','576x576',
        '-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p',str(input_path)],stdin=subprocess.PIPE)
    for idx in indices:
        src=Image.fromarray(frames[idx]);im=Image.new('RGB',(768,768),'white')
        im.paste(src.crop((208,0,976,720)),(0,24));pipe.stdin.write(im.resize((576,576),Image.Resampling.LANCZOS).tobytes())
    pipe.stdin.close();assert pipe.wait()==0
    protocol={'hypothesis':'Additional views of the same fall retain coherent action/timing and supply identifiable hidden limbs for multiview recovery.',
        'source':str(VIDEO),'character':str(NEUTRAL),'source_indices':indices.tolist(),'source_times':(indices/24).tolist(),
        'input_frames':41,'input_fps':fps,'input_duration_seconds':5,'timestamp_error_note':'Exact original frame timestamps retained. Uniform input-container timing differs slightly; review must use the original source index mapping.',
        'crop_pad_resize':{'crop':[208,0,768,720],'pad_top_bottom':24,'square':768,'output':576,'background':'original source plus white padding','upstream_image_frame_ratio':.9},
        'model':'stabilityai/sv4d2.0','upstream_commit':REF,'steps':50,'seed':23,'relative_azimuths':[60,120,180,240],
        'relative_elevation':0,'encoding_t':1,'decoding_t':1,
        'window_note':'Unmodified upstream 41-frame schedule visits windows 0..20,20..40,20..40; overlapping final window is repeated. Inspect consistency at the 20-frame boundary.',
        'budget':'One inference job, existing pod only, 30-minute complete GPU section; stop before local visual/correspondence review.',
        'services':'SV4D only. Same saved video and conditioned SkinTokens rig; no new fal, R-DMesh or SkinTokens call. Tracking/solve only if generated views pass consistency and correspondence checks.',
        'gate':'Check initial character identity, full-body fall and landing timing, both hands/boots, view stability and final prone state. Camera angles are requested estimates, not calibrated observations. Reject inconsistent views before solving.',
        'hashes':{str(p):sha(p) for p in [VIDEO,NEUTRAL,input_path,Path(__file__),OUT/'upstream_sample.py',Path('experiments/setup_sv4d.sh')]}}
    dump(OUT/'protocol.json',protocol)


def gpu():
    prepare()
    if (OUT/'gpu_complete.json').exists():
        for path,h in json.loads((OUT/'gpu_complete.json').read_text())['hashes'].items():assert sha(path)==h
        print('Using saved multiview generation');return
    if (OUT/'inference_job.json').exists():raise RuntimeError('Existing inference submission; recover it before retrying')
    backend=ExistingPod(Settings());pod=backend.find_pod();assert pod and pod['id']==POD
    start=time.monotonic();jobs=[];client=None
    def timeout(*args):raise TimeoutError('30-minute GPU trial budget reached')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(1800)
    try:
        backend.up(wait_setup=False);client=backend.client(ensure_setup=False)
        base='/workspace/animagic/sv4d';env='/tmp/animagic-sv4d-venv/bin/python'
        probe=client.exec(f'test -x {env} && test -s /workspace/weights/sv4d/sv4d2.safetensors && test -f {base}/setup_complete',timeout=30)
        dump(OUT/'preflight.json',probe)
        if probe['rc']!=0:
            client.put(Path('experiments/setup_sv4d.sh'),f'{base}/salvage_setup.sh')
            jid=client.job(f'bash {base}/salvage_setup.sh',env={'HF_HOME':'/workspace/weights/sv4d/hf_cache','HF_HUB_ENABLE_HF_TRANSFER':'0'})
            jobs.append(jid);dump(OUT/'setup_job.json',{'id':jid});client.wait_job(jid,timeout=600,poll=15,log=print,label='isolated SV4D setup')
        audit=client.exec(f'cd {base}/generative-models && git rev-parse HEAD && sha256sum scripts/sampling/simple_video_sample_4d2.py',timeout=30)
        dump(OUT/'remote_source.json',audit);assert audit['rc']==0 and REF in audit['stdout'] and sha(OUT/'upstream_sample.py') in audit['stdout']
        remote=f'{base}/salvage_fall_{uuid4().hex[:12]}';client.put(OUT/'input.mp4',f'{remote}/input.mp4')
        cmd=(f'{env} -u scripts/sampling/simple_video_sample_4d2.py --input_path {remote}/input.mp4 '
            f'--model_path /workspace/weights/sv4d/sv4d2.safetensors --output_folder {remote}/outputs '
            '--num_steps 50 --n_frames 41 --encoding_t 1 --decoding_t 1 --img_size 576 --seed 23')
        jid=client.job(cmd,cwd=f'{base}/generative-models',env={'HF_HOME':'/workspace/weights/sv4d/hf_cache',
            'HF_HUB_ENABLE_HF_TRANSFER':'0','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'})
        jobs.append(jid);dump(OUT/'inference_job.json',{'id':jid,'command':cmd,'remote':remote});print('Submitted',jid,flush=True)
        status=client.wait_job(jid,timeout=1500,poll=15,log=print,label='SV4D fall');dump(OUT/'inference_status.json',status)
        folder=OUT/'outputs';folder.mkdir(exist_ok=True)
        for name in ['000000_process_input.mp4']+[f'000000_v{i:03d}.mp4' for i in range(1,5)]:
            client.get(f'{remote}/outputs/sv4d2/{name}',folder/name)
        client.get(status['log'],OUT/'inference.log')
        dump(OUT/'gpu_complete.json',{'hashes':{str(p):sha(p) for p in folder.glob('*.mp4')},'new_inference_jobs':1})
    except BaseException as exc:
        dump(OUT/'failure.json',{'type':type(exc).__name__,'message':str(exc)});raise
    finally:
        signal.alarm(0)
        if client:
            for jid in jobs:
                try:dump(OUT/(jid+'_final.json'),client.job_status(jid,tail=50000))
                except Exception:pass
        backend.stop();pod=backend.find_pod()
        dump(OUT/'pod_final.json',{'id':pod['id'],'status':pod['desiredStatus'],'seconds':time.monotonic()-start})
        print('GPU stopped',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','gpu']);a=p.parse_args();globals()[a.stage]()
