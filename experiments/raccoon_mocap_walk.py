"""Nonhuman video-to-animation trial, using the shared MoCap worker and decoder."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic import mocap
from animagic.mocap_config import MocapConfig
from animagic.mocap_review import skeleton_preview

OUT=ROOT/'experiments/out/raccoon_mocap_walk'
RIG=ROOT/'runs/raccoon-fresh/rig/rig_data.npz'
VIDEO=ROOT/'runs/raccoon-fresh/concepts/the-raccoon-walks-forward-at-a-relaxed-pace-on-a--side_high--tex/video/clip_00.mp4'
OLD=ROOT/'experiments/out/salvage_mocapanything'
CONFIG=MocapConfig(python=OLD/'venv/bin/python',upstream=OLD/'upstream',models=OLD/'models',device='mps',frames=192,foreground='rmbg',reference_view='three_quarter',decoder='geometric')
def save(n,x):mocap.write_json(OUT/n,x)
def result(stage):return json.loads((OUT/stage/'result.json').read_text())
def folder(name):
    p=OUT/name;p.mkdir(exist_ok=False);return p

def prepare():
    assert not (OUT/'protocol.json').exists()
    r=load_rig(RIG);camera_path=ROOT/'runs/raccoon-fresh/rig/turnaround/cameras.json';cams=json.loads(camera_path.read_text())
    z=mocap.rig_contract(r,cams['cameras']['side_high'],cams['cameras']['three_quarter'])
    np.savez_compressed(OUT/'rig_base.npz',**z)
    labels={0:'Pelvis',1:'TailBase',2:'Tail1',3:'Tail2',4:'Tail3',5:'TailTip',6:'Spine',7:'Chest',8:'NeckBase',9:'Neck',10:'Head',11:'Snout',12:'LeftEarBase',13:'LeftEarTip',14:'RightEarBase',15:'RightEarTip'}
    for start,side,limb,parts in [(16,'Left','Front',['Shoulder','Elbow','Wrist','Paw','Toe']),(21,'Right','Front',['Shoulder','Elbow','Wrist','Paw','Toe']),(26,'Left','Hind',['Hip','Knee','Hock','Ankle','Toe']),(31,'Right','Hind',['Hip','Knee','Hock','Ankle','Toe'])]:
        for j,part in enumerate(parts):labels[start+j]=side+limb+part
    mapping={n:labels[int(n.split('_')[1])] for n in r.bone_names}
    assert len(set(mapping.values()))==r.n_bones
    save('joint-semantics.json',dict(mapping=mapping,source='Agent anatomy annotation from rest joint positions, hierarchy and inspected animal views; a declared semantic prior, not learned labels.',geometry_changed=False,skin_changed=False))
    inputs=[RIG,VIDEO,OUT/'reference.png',camera_path,OLD/'models/weights/video2pos2rot_epoch60.pt',Path(__file__),ROOT/'experiments/render_raccoon_mocap_reference.py',Path(mocap.__file__),ROOT/'animagic/remote/mocapanything_worker.py',OUT/'joint-semantics.json']
    save('protocol.json',dict(date='2026-09-15',path='Novel-motion nonhuman video reconstruction',character='Saved Hunyuan raccoon with unchanged 36-bone SkinTokens rig',
        hypothesis='MoCapAnything V2 recovers quadruped walk/stop/head-turn motion when given paired reference anatomy and explicit joint semantics.',
        source='Same saved 192-frame, 24 FPS tracking-colored raccoon video; no new generation or human motion input.',
        source_review='Inspected 12 phases: visible quadruped strides for roughly five seconds, then head/body look-around. Accepted for diagnostic inference. Far limbs remain occluded; source geometry changes during turning.',
        reference='Matching tracking material on the actual rest rig, three-quarter camera. Source camera is the original side_high view. Both camera rotations retained separately.',
        budget='One full video inference plus one exact static reference control. Compare geometric joint decoding and untouched learned rotations. No parameter sweep, contact fit, smoothing or skin repair.',
        actual_services='Local MPS BRIA foreground, DINOv2, T5 and MoCapAnything; local Blender review. No human model, no SAM, no new cloud GPU or SkinTokens.',
        gates='Inspect four-limb coordination, torso/tail/head continuity and both views before any skin claim. Reject collapse, gross limb rotation or source action mismatch. Skin is separately unqualified from old paw problems.',
        limitations=['This is direct raccoon-rig-conditioned inference, not independent canonical-animal recovery.','Tracking colors and stylized source differ from natural animal footage.','Semantic joint labels are explicit manual prework.','Source camera is inherited from the image reference, not independently calibrated through the video.','Root trajectory/contact and unseen rotations unknown.'],
        frames=192,fps=24,playback='one-shot walking then looking around; no artificial loop closure',
        upstream_commit='c99fb22c2f6001958c73c197065322b98ca0b93b',weights_revision='4b8c28e69aea9e39610264818d83153d59219bd6',
        hashes={str(p.relative_to(ROOT)):mocap.sha(p) for p in inputs}))
    save('runtime.json',CONFIG.model_dump(mode='json'))
    p=folder('inputs');mocap.worker(CONFIG,'inputs',p,video=str(VIDEO),reference=str(OUT/'reference.png'),rig_input=str(OUT/'rig_base.npz'))

def features():
    assert json.loads((OUT/'input-review.json').read_text())['proceed']
    z=dict(np.load(result('inputs')['rig_input']));mapping=json.loads((OUT/'joint-semantics.json').read_text())['mapping']
    # Aliases affect only the text encoder. Ordered geometry and actual bone IDs
    # remain intact for prediction, decoding, skinning and export.
    z['names']=np.array([mapping[n] for n in z['names']]);np.savez_compressed(OUT/'semantic-rig-input.npz',**z)
    i=result('inputs');mocap.worker(CONFIG,'features',folder('features'),rig_input=str(OUT/'semantic-rig-input.npz'),crops=i['crops'],reference=i['reference'],seed=42)

def predict():
    i=result('inputs');f=result('features')
    mocap.worker(CONFIG,'predict',folder('predict'),rig_input=i['rig_input'],image_features=f['image_features'],joint_features=f['joint_features'],seed=42)
    z=np.load(f['image_features']);np.savez_compressed(OUT/'neutral-features.npz',reference=z['reference'],video=np.repeat(z['reference'][None],16,0))
    mocap.worker(CONFIG,'predict',folder('neutral'),rig_input=i['rig_input'],image_features=str(OUT/'neutral-features.npz'),joint_features=f['joint_features'],seed=42)

def decode():
    r=load_rig(RIG);i=result('inputs');p=result('predict');reports={}
    for mode in ['geometric','learned']:
        dest=folder(mode);reports[mode]=mocap.decode_prediction(r,i['rig_input'],p['raw_prediction'],dest,mode)
        skeleton_preview(SimpleNamespace(ffmpeg_bin='ffmpeg'),r,dest/'motion.npz',Path(i['rig_input']),Path(i['crops']),dest)
    save('decode-results.json',reports)
    z=np.load(i['rig_input']);n=np.load(result('neutral')['raw_prediction']);N,NR=mocap.fk(mocap.rotation6d(n['rot6d']),z['rest'],r.parents)
    raw=np.load(p['raw_prediction']);lengths=np.linalg.norm(z['rest'][1:]-z['rest'][r.parents[1:]],axis=-1)
    ratios=np.linalg.norm(raw['position'][:,1:]-raw['position'][:,r.parents[1:]],axis=-1)/lengths
    stat=lambda x:dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))
    save('metrics.json',dict(neutral_pose_mean_error_over_height=float(np.linalg.norm(n['position']-z['ref'],axis=-1).mean()*float(z['scale'])/np.ptp(r.verts_arm[:,2])),neutral_fk_mean_error_over_height=float(np.linalg.norm(N-z['ref'],axis=-1).mean()*float(z['scale'])/np.ptp(r.verts_arm[:,2])),raw_bone_length_relative_error=stat(abs(ratios-1)),limitations='Neutral errors are matched known-reference diagnostics; video bone lengths and position/FK agreement do not measure true motion accuracy.'))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['prepare','features','predict','decode']);globals()[a.parse_args().stage]()
