"""Local GVHMR setup gate and bounded inference on the frozen control/fall.

Run with .venv-gvhmr/bin/python. Body models must be supplied by their licensee.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/temporal_human_recovery'
os.environ.setdefault('GVHMR_CHECKPOINTS',str(OUT/'checkpoints'))
os.environ.setdefault('GVHMR_BODY_MODELS',str(OUT/'body_models'))


def save(p,x):
    p.write_text(json.dumps(x,indent=2,default=str)+'\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def preflight():
    import torch
    from gvhmr.utils.assets import ASSETS, BODY_MODEL_ROOT
    body=BODY_MODEL_ROOT/'smplx/SMPLX_NEUTRAL.npz'
    checkpoints={name:dict(path=str(a.path),exists=a.path.exists(),bytes=a.path.stat().st_size if a.path.exists() else 0,expected_bytes=a.size) for name,a in ASSETS.items() if a.group=='demo'}
    report=dict(gvhmr=importlib.metadata.version('gvhmr'),torch=torch.__version__,mps_available=torch.backends.mps.is_available(),body_model=str(body),body_present=body.exists(),checkpoints=checkpoints,checkpoint_revision='336150c798625df08c2249ff5c1179b737fca5b5',scope='Setup readiness only; no motion inference or quality acceptance.')
    report['ready']=report['body_present'] and all(c['bytes']==c['expected_bytes'] for c in checkpoints.values())
    save(OUT/'local-preflight.json',report)
    print(json.dumps(report,indent=2),flush=True)
    return report


def run(case):
    info=preflight()
    if not info['ready']:
        raise SystemExit('Local inference not started: supply the missing registered body model / complete checkpoints shown above.')
    import gvhmr
    import numpy as np
    d=OUT/('local_'+case)
    d.mkdir(exist_ok=True)
    if (d/'started.json').exists():
        raise SystemExit('This inference was already attempted; inspect cached outputs and error before another run.')
    inp=json.loads((OUT/case/'input.json').read_text())
    video=OUT/case/'input-30fps.mp4'
    assert sha(video)==inp['input_sha256']
    assert sha(ROOT/inp['source'])==inp['source_sha256']
    extra=dict(intrinsics=str(OUT/'control-intrinsics.json')) if case=='control' else {}
    save(d/'started.json',dict(time=time.time(),case=case,video_sha256=sha(video),body_sha256=sha(Path(info['body_model'])),script_sha256=sha(Path(__file__)),settings=dict(static_camera=True,flip_test=False,device='mps' if info['mps_available'] else 'cpu',**extra)))
    try:
        pipe=gvhmr.pipeline('human-motion-recovery',model='ryanrudes/gvhmr',device='mps' if info['mps_available'] else 'cpu')
        result=pipe(str(video),static_camera=True,flip_test=False,render=False,output_dir=str(d/'cache'),**extra)
        result.save_npz(d/'motion.npz')
        # Save actual canonical geometry for local inspection; no target retarget.
        np.savez_compressed(d/'body.npz',vertices_world=result.vertices_world_smplx.cpu().numpy(),vertices_camera=result.vertices_camera_smplx.cpu().numpy(),joints_world=result.joints_world_smplx.cpu().numpy(),joints_camera=result.joints_camera_smplx.cpu().numpy(),fps=result.fps)
        save(d/'execution.json',dict(frames=result.num_frames,fps=result.fps,camera=result.camera,status='inference completed, needs visual/contact review',motion_sha256=sha(d/'motion.npz')))
    except Exception as exc:
        save(d/'error.json',dict(type=type(exc).__name__,message=str(exc)))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight','run']);p.add_argument('case',nargs='?',choices=['control','fall']);a=p.parse_args()
    if a.stage=='preflight':preflight()
    else:run(a.case)
