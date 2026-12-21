"""Bounded hosted GVHMR control/fall trial; never resubmit ambiguous jobs."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/out/temporal_human_recovery'
HOST = 'https://ryanrudes-gvhmr-demo.hf.space'


def save(p, value):
    p.write_text(json.dumps(value, indent=2, default=str) + '\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    assert not (OUT / 'protocol.json').exists()
    sources = dict(control=ROOT/'experiments/out/salvage_run_control/reference/source_run.mp4', fall=ROOT/'experiments/out/salvage_goofy_fall/reference.mp4')
    for case, p in sources.items():
        d = OUT / case
        d.mkdir(exist_ok=True)
        subprocess.run(['ffmpeg','-y','-v','error','-i',str(p),'-vf','fps=30','-an','-c:v','libx264','-crf','15','-pix_fmt','yuv420p',str(d/'input-30fps.mp4')],check=True)
        save(d/'input.json',dict(source=str(p.relative_to(ROOT)),source_sha256=sha(p),input_sha256=sha(d/'input-30fps.mp4'),preparation='Resample 24 to 30 FPS preserving duration; repeat/drop native images, no optical flow, no new generation.'))
    save(OUT/'protocol.json',dict(date='2026-09-13',path='Novel-motion video reconstruction, independent temporal human recovery',backend=HOST,host_revision='9dfc25765e75bd668076e441f48a05835772dcb6',hypothesis='Temporal GVHMR recovery separates camera/world orientation and yields coherent human motion before target adaptation.',cases='Known Soldier Run control first; unchanged Salvage fall only after control inference is usable.',budget='At most one control and one fall request. Stop on service/configuration failure; no parameter sweep. Public hosted service, no provisioned paid pod.',inputs={k:dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for k,p in sources.items()},evaluation='Check finite continuous output, timing, known control camera/pose agreement, root/facing stability; inspect source and world views. Camera-relative and world-relative quantities remain separate. No automatic acceptance from output generation.',camera='Static for both clips. Control intrinsics reconstructed from saved renderer; fall intrinsics unknown, provider heuristic explicitly recorded.',excluded='No target rig, SkinTokens, MoCapAnything, SAM3D poses, skin edits, opening blends, generated extra views or new source video.',script_sha256=sha(Path(__file__))))


def run(case):
    from gradio_client import Client, handle_file
    d = OUT / case
    assert not (d/'submission_started.json').exists(), 'Request already attempted; inspect persisted state, do not blindly resubmit.'
    inp = json.loads((d/'input.json').read_text())
    assert sha(d/'input-30fps.mp4') == inp['input_sha256']
    assert sha(ROOT/inp['source']) == inp['source_sha256']
    c = Client(HOST, download_files=False, verbose=False)
    args = dict(video_path=handle_file(str(d/'input-30fps.mp4')),static_camera=True,camera_backend='simplevo',flip_test=False,hub_repo='ryanrudes/gvhmr',hub_revision='',detector='yolo',pose2d='vitpose',backbone='hmr2',native_smplx=True,render_overlay=True,intrinsics_file=handle_file(str(OUT/'control-intrinsics.json')) if case=='control' else None)
    save(d/'arguments.json',args)
    save(d/'submission_started.json',dict(time=time.time(),host=HOST,session_hash=c.session_hash))
    job=c.submit(**args,api_name='/run')
    previous=None
    while not job.done():
        status=job.status()
        save(d/'status.json',dict(time=time.time(),status=str(status),session_hash=c.session_hash,event_ids=list(c.pending_event_ids)))
        desc=str(status)
        if desc != previous:
            print(desc,flush=True)
            previous=desc
        time.sleep(5)
    try:
        result=job.result()
        save(d/'result.json',result)
        print(json.dumps(result,default=str),flush=True)
    except Exception as e:
        save(d/'error.json',dict(type=type(e).__name__,message=str(e),time=time.time()))
        print('ERROR',type(e).__name__,str(e),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);p.add_argument('case',nargs='?',choices=['control','fall']);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:run(a.case)
