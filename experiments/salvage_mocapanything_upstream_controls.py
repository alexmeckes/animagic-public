"""Frozen articulated-image controls for the raw MoCapAnything stages.

prepare uses repo Python; features/baseline/candidate use the isolated model env.
No candidate cleanup, fitted trajectories or changed model weights.
"""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
ORIGINAL=ROOT/'experiments/out/salvage_mocapanything'
BASE=ROOT/'experiments/out/salvage_mocapanything_corrected'
OUT=ROOT/'experiments/out/salvage_mocapanything_upstream_controls'
RIG=ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz'
UP=ORIGINAL/'upstream';sys.path.insert(0,str(UP))
LABELS=['neutral','arms_lowered','elbow_bends','left_step','forward_reach','prone_reach']
VIEWS=['side','three_quarter']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


def prepare():
    from scipy.spatial.transform import Rotation
    import torch
    from animagic.rig import load_rig
    from experiments.salvage_mocapanything_kinematic import fk
    from experiments.salvage_mocapanything_hinges import anatomy
    assert not OUT.exists(), 'Preserve the existing experiment; no implicit rerun'
    OUT.mkdir()
    rig=load_rig(RIG);axes,limits=anatomy(rig);J=rig.n_bones
    local=np.tile(np.eye(3),(len(LABELS),J,1,1))
    rot=lambda axis,deg:Rotation.from_rotvec(np.asarray(axis)*np.deg2rad(deg)).as_matrix()
    for i in range(1,len(LABELS)):
        armangle=[0,70,45,60,5,-40][i]
        local[i,13]=rot([0,1,0],armangle);local[i,19]=rot([0,-1,0],armangle)
        elbow=[0,10,90,20,50,35][i]
        local[i,14]=rot(axes[2],elbow);local[i,20]=rot(axes[3],elbow)
    local[3,1]=rot([-1,0,0],35);local[3,2]=rot(axes[0],65)
    local[3,6]=rot(axes[1],15)
    local[4,0]=rot([1,0,0],40);local[4,2]=rot(axes[0],25);local[4,6]=rot(axes[1],40)
    local[5,0]=rot([1,0,0],90);local[5,2]=rot(axes[0],25);local[5,6]=rot(axes[1],10)
    p,g=fk(torch.tensor(local),torch.tensor(rig.heads),rig.parents)
    np.savez_compressed(OUT/'known_poses.npz',local=local,position=p.numpy(),R=g.numpy(),labels=LABELS)
    camera=json.loads((ROOT/'experiments/out/salvage_fall_multiview/cameras.json').read_text())['cameras']['v0']
    other=json.loads(json.dumps(camera));Q=rot([0,0,1],-45);mat=np.array(other['matrix_world'])
    mat[:3,:3]=Q@mat[:3,:3];mat[:3,3]=Q@mat[:3,3]
    other['matrix_world']=mat.tolist();other['location']=mat[:3,3].tolist()
    dump('cameras.json',dict(side=camera,three_quarter=other))
    paths=[RIG,ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb',BASE/'rig_input.npz',BASE/'image_features.npz',BASE/'batch.npz',BASE/'converted.npz',BASE/'joint_t5.npy',BASE/'reference_crop.png',ORIGINAL/'models/weights/video2pos2rot_epoch60.pt',Path(__file__),OUT/'known_poses.npz',OUT/'cameras.json']
    dump('protocol.json',dict(workflow='Novel-motion video reconstruction; upstream inference diagnosis',
        character='Same conditioned SkinTokens Salvage deckhand; frozen rig and binding',
        hypothesis='A reference with separated limbs may condition raw video-to-joint inference better than the collapsed side reference.',
        services='Blender control renders; local MPS float32 DINO and MoCapAnything. No remote GPU, video generation, new SkinTokens or downstream fitting.',
        budget='Six fixed poses x two views; baseline predicted-pose and oracle-pose rotation controls. At most one three-quarter reference variant on the same controls and one saved fall inference. No sweep.',
        controls='16 repeats of each known articulated render. Static controls isolate pose recovery; not a known dynamic fall. Exact-pose rotation controls are diagnosis only and never feed the fall.',
        candidate='Change only reference image plus its matching camera-space reference joint positions and root rotation. Same video features, topology, names, scale, model weights and precision. Reference-only rotation memory must follow the same reference.',
        metrics='Raw position and rotation-FK MPJPE in rig units, per-region and per-pose; length ratios, near/far failures, known global tilt. Compare raw fall stages and preserve regressions. No numerical threshold approves visual delivery.',
        observed=['Exact rest hierarchy, rendered pose coordinates and camera matrices'],
        inferred=['Character-specific calibration articulations, material appearance; source-video camera remains an assumption'],
        unknown=['True AI-video 3D joints, hidden motion, contacts, root travel, skin qualification, dynamic generalization'],
        hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}))


def features():
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, Dinov2Model
    from experiments.salvage_mocapanything import crop_alpha
    assert not (OUT/'control_features.npz').exists()
    device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(6)
    processor=AutoImageProcessor.from_pretrained(str(ORIGINAL/'models/dino'),local_files_only=True,use_fast=False)
    model=Dinov2Model.from_pretrained(str(ORIGINAL/'models/dino'),local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    paths=[];boxes={};start=time.monotonic()
    for view in VIEWS:
        folder=OUT/'crops'/view;folder.mkdir(parents=True,exist_ok=True)
        for label in LABELS:
            path=OUT/'renders'/view/f'{label}.png';rgba=np.array(Image.open(path).convert('RGBA'))
            # Alpha is available exactly for controls; retain it rather than infer from RGB.
            crop,box=crop_alpha(rgba[...,:3],rgba[...,3]);dest=folder/f'{label}.png';crop.save(dest)
            paths.append(dest);boxes[f'{view}/{label}']=box
    data=[]
    with torch.inference_mode():
        for i in range(0,len(paths),4):
            pixels=processor(images=[Image.open(p).convert('RGB') for p in paths[i:i+4]],return_tensors='pt').pixel_values.to(device)
            # Save the exact resized/normalized encoder tensors for auditing.
            np.save(OUT/f'encoder_pixels_{i:02d}.npy',pixels.cpu().numpy())
            data.append(model(pixels).last_hidden_state.cpu().numpy())
    np.savez_compressed(OUT/'control_features.npz',features=np.concatenate(data).reshape(2,6,257,1024))
    dump('crops.json',boxes);dump('feature_execution.json',dict(device=device,precision='float32',seconds=time.monotonic()-start,images=len(paths)))


def run(candidate=False):
    import torch,yaml
    from utils.config_utils import instantiate_from_config
    from utils.transforms3d import rotation_6d_to_matrix
    from experiments.salvage_mocapanything import fk
    folder=OUT/('candidate' if candidate else 'baseline');assert not folder.exists();folder.mkdir()
    protocol=json.loads((OUT/'protocol.json').read_text())
    for path,digest in protocol['hashes'].items(): assert sha(ROOT/path)==digest,path
    device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(6);torch.manual_seed(42)
    z=np.load(BASE/'rig_input.npz');J=len(z['parents']);features=np.load(OUT/'control_features.npz')['features']
    known=np.load(OUT/'known_poses.npz');cameras=json.loads((OUT/'cameras.json').read_text())
    viewA=[]
    for view in VIEWS:
        u,_,vt=np.linalg.svd(np.array(cameras[view]['matrix_world'])[:3,:3].T);viewA.append(u@vt)
    cfg=yaml.safe_load((UP/'examples/custom_rig/inference.yaml').read_text())
    model=instantiate_from_config(cfg['model']).float()
    cp=torch.load(ORIGINAL/'models/weights/video2pos2rot_epoch60.pt',map_location='cpu',weights_only=True)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in cp['model'].items()},strict=True);del cp
    model=model.to(device).eval()
    basebatch=dict(np.load(BASE/'batch.npz'));results=[];truths=[];oracle=[];rows=[]
    tensor=lambda a:torch.as_tensor(np.array(a)[None],device=device)
    def makebatch(feat,truth=None):
        T=len(feat);values={k:v.copy() for k,v in basebatch.items()}
        values['image_embed']=feat
        for key in ['position','rot6d_a']:values[key]=np.repeat(values[key][:1],T,axis=0)
        if candidate:
            ref=(z['heads']-z['heads'][0])@viewA[1].T/float(z['scale'])
            ref6=np.tile(np.eye(3),(J,1,1));ref6[0]=viewA[1]@z['C'].T;ref6=ref6[:,:2,:].reshape(J,6)
            values['ref_position'][:J]=ref;values['ref_rot6d_a'][:J]=ref6
            values['ref_image_embed']=features[1,0]
            values['memory_pose'][0,:J]=ref;values['memory_rot6d'][0,:J]=ref6
            values['position'][:,:J]=ref;values['rot6d_a'][:,:J]=ref6
        if truth is not None:values['position'][:,:J]=truth
        b={k:tensor(v) for k,v in values.items()};b['species']=['Salvage']
        return b,values
    def infer(feat,truth=None,mode='pred'):
        b,values=makebatch(feat,truth);attention=dict(cfg['model']['attention_kwargs'],seq_len=len(feat))
        with torch.inference_mode():result=model(b,attention_kwargs=attention,pose_source_mode=mode)
        pos=result['pred_position'][0,:,:J].cpu().numpy();r6=result['pred_rot6d'][0,:,:J].cpu().numpy()
        local=rotation_6d_to_matrix(torch.tensor(r6)).numpy();p,g=fk(local,z['rest'],z['parents'])
        return pos,r6,p,g,values
    start=time.monotonic()
    for vi,view in enumerate(VIEWS):
        for pi,label in enumerate(LABELS):
            gt=(known['position'][pi]-z['heads'][0])@viewA[vi].T/float(z['scale'])
            feat=np.repeat(features[vi,pi][None],16,axis=0)
            pos,r6,p,g,values=infer(feat)
            op=None
            if not candidate:
                _,_,op,_,_=infer(feat,np.repeat(gt[None],16,axis=0),'gt')
                oracle.append(op*float(z['scale']))
            results.append(dict(position=pos*float(z['scale']),rot6d=r6,fk=p*float(z['scale'])))
            truths.append(gt*float(z['scale']))
            rows.append(dict(view=view,pose=label,position_mpjpe=float(np.linalg.norm(pos-gt,axis=-1).mean()*z['scale']),
                             fk_mpjpe=float(np.linalg.norm(p-gt,axis=-1).mean()*z['scale']),
                             oracle_fk_mpjpe=None if op is None else float(np.linalg.norm(op-gt,axis=-1).mean()*z['scale'])))
            print(json.dumps(rows[-1]),flush=True)
    np.savez_compressed(folder/'controls.npz',position=np.array([r['position'] for r in results]),
        fk=np.array([r['fk'] for r in results]),rot6d=np.array([r['rot6d'] for r in results]),truth=truths,
        oracle_fk=np.array(oracle),view_A=viewA)
    report=dict(device=device,seconds=time.monotonic()-start,rows=rows,position_mean=float(np.mean([r['position_mpjpe'] for r in rows])),fk_mean=float(np.mean([r['fk_mpjpe'] for r in rows])))
    (folder/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    if candidate:
        # Full saved fall: no supplied target joints, no oracle or kinematic repair.
        feat=np.load(BASE/'image_features.npz')['video'];pos,r6,p,g,values=infer(feat)
        np.savez_compressed(folder/'fall_batch.npz',**values)
        np.savez_compressed(folder/'raw_prediction.npz',position=pos,rot6d=r6)
        world=pos*float(z['scale'])@z['A'];wp=p*float(z['scale'])@z['A'];R=z['A'].T@g@z['C']
        np.savez_compressed(folder/'converted.npz',world_pose=world,world_fk=wp,R=R,t=wp+z['heads'][0]-z['heads'],local_rot=rotation_6d_to_matrix(torch.tensor(r6)).numpy())
        (folder/'fall_execution.json').write_text(json.dumps(dict(device=device,frames=len(feat),strict_load=True,precision='float32',pose_source='pred',fall_video_features_unchanged=bool(np.array_equal(feat,values['image_embed']))),indent=2)+'\n')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','features','baseline','candidate'])
    stage=p.parse_args().stage
    run(stage=='candidate') if stage in ['baseline','candidate'] else globals()[stage]()
