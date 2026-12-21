"""One exact starting-image recovery plus a known-joint decoder control."""
import json
import sys
import subprocess
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.mocap_pipeline import run_mocap_concept
from animagic.mocap import decode_prediction
from animagic.rig import load_rig
from experiments.salvage_goofy_fall import sha,dump

OUT=ROOT/'experiments/out/salvage_neutral_recovery'
CHAR=ROOT/'runs/salvage-conditioned-tumble'
IMAGE=CHAR/'rig/turnaround/side_high_tracking.png'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((ROOT/'experiments/out/salvage_walk_first/mocap-config.json').read_text())
    dump(OUT/'config.json',config)
    inputs=[Path(__file__),IMAGE,CHAR/'rig/rig_data.npz',CHAR/'rig/rigged.glb',Path(config['cameras']),Path(config['reference_image']),OUT/'config.json',ROOT/'animagic/mocap.py',ROOT/'animagic/pose_decode.py',ROOT/'animagic/remote/mocapanything_worker.py']
    data=dict(hypothesis='The exact neutral source separates image-to-joint recovery error from geometric decoding error on known joints.',
        budget='One 64-frame local MPS static-clip prediction; one known-joint geometric decode without new inference. No tuning or regeneration.',
        known='Original neutral starting PNG, rest skeleton and source camera; 120 exact repeated frames at 24 FPS, lossless RGB video.',
        controls='Predicted joints, learned rotations and selected geometric rotations versus rest truth. Exact camera-normalized rest joints into the same decoder; learned-rotation fields in that control remain original predictions and are not oracle rotations.',
        fixed='Same rig, paired three-quarter reference, MPS float32 runtime, RMBG preprocessing and geometric decoder as walk.',
        limits='Neutral self-calibration only, not held-out or motion generalization. Foreground remains inferred; any upstream failure includes conditioning/encoder/model, not necessarily neural weights alone. No skin repair or production acceptance.',
        hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs})
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==data
    else:dump(p,data)
    if not (OUT/'reference.mkv').exists():
        subprocess.run(['ffmpeg','-y','-v','error','-loop','1','-framerate','24','-i',str(IMAGE),'-frames:v','120','-c:v','ffv1','-pix_fmt','bgr0',str(OUT/'reference.mkv')],check=True)


def recover():
    for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert sha(ROOT/p)==h,p
    settings=Settings(motion_source='mocapanything',mocap_config=OUT/'config.json',allow_unqualified_rig=True,preview=True,preview_size=640,max_verts=100000,character_profile=ROOT/'profiles/salvage-humanoid-qualification.json')
    result=run_mocap_concept(settings,CHAR.name,'exact neutral pose diagnostic',source_video=OUT/'reference.mkv',view='side',playback='one-shot',seed=20260912)
    dump(OUT/'result.json',result)
    manifest=json.loads((Path(result['dir'])/'manifest.json').read_text())
    stages={k:v['outputs'] for k,v in manifest['stages'].items() if v['status']=='done'}
    dump(OUT/'stages.json',stages)
    rig=load_rig(CHAR/'rig/rig_data.npz');z=np.load(stages['inputs']['rig_input']);raw=np.load(stages['predict']['raw_prediction'])
    exact=(rig.heads-rig.heads[0])@z['A'].T/float(z['scale'])
    path=OUT/'oracle-raw.npz'
    np.savez_compressed(path,position=np.repeat(exact[None],64,axis=0),rot6d=raw['rot6d'])
    oracle=OUT/'oracle';oracle.mkdir(exist_ok=True)
    decode_prediction(rig,stages['inputs']['rig_input'],path,oracle)
    print('Completed static recovery and exact-joint decoder control',flush=True)


if __name__=='__main__':
    prepare() if sys.argv[1]=='prepare' else recover()
