"""Bounded MoCapAnything V2 custom-rig trial; no donor motion or production defaults.

Run prepare/features/predict with out/salvage_mocapanything/venv/bin/python.
Upstream and pinned model downloads are recorded beside outputs. All predictions
remain root-relative. The custom batch adapter replaces the FBX dataset builder.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/out/salvage_mocapanything'
UP = OUT / 'upstream'
sys.path.insert(0, str(UP))
RIG = ROOT / 'runs/salvage-conditioned-tumble/rig/rig_data.npz'
VIDEO = ROOT / 'experiments/out/salvage_goofy_fall_rdmesh/conditioning_audit/matted.mp4'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


def frames(path):
    cap = cv2.VideoCapture(str(path)); result = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        result.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return result, fps


def crop_alpha(rgb, alpha):
    """Upstream supplied-alpha crop/white composite/10% padding, CPU equivalent."""
    y, x = np.where(alpha > 0)
    assert len(x)
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)
    w, h = x1-x0, y1-y0
    a = alpha.astype(np.float32)[..., None] / 255
    comp = np.clip(rgb*a + 255*(1-a), 0, 255).astype(np.uint8)
    px = int(w*.1) if w > h else int(int(h*.1)+(h-w)/2)
    py = int(int(w*.1)+(w-h)/2) if w > h else int(h*.1)
    image = ImageOps.expand(Image.fromarray(comp[y0:y1, x0:x1]), (px, py, px, py), fill='white')
    return image, [x0, y0, x1, y1, px, py]


def fk(local, rest, parents):
    local = np.asarray(local)
    gp = np.zeros(local.shape[:-2]+(3,)); gr = np.zeros_like(local)
    for j, p in enumerate(parents):
        if p < 0:
            gr[..., j, :, :] = local[..., j, :, :]
        else:
            gr[..., j, :, :] = gr[..., p, :, :] @ local[..., j, :, :]
            gp[..., j, :] = gp[..., p, :] + np.einsum('...ab,b->...a', gr[..., p, :, :], rest[j]-rest[p])
    return gp, gr


def prepare():
    z = np.load(RIG); heads = z['heads']; parents = z['parents']
    assert np.allclose(z['arm_world'], np.eye(4))
    assert parents[0] == -1 and all(0 <= parents[j] < j for j in range(1,len(parents)))
    names = json.loads(str(z['bone_names'])); J = len(names)
    cam_path = ROOT/'experiments/out/salvage_fall_multiview/cameras.json'
    cam = json.loads(cam_path.read_text())['cameras']['v0']
    # Camera looks down -Z; upstream composite_render also views from +Z.
    # Orthogonalize Blender float32 serialization before converting rotations.
    u, _, vt = np.linalg.svd(np.array(cam['matrix_world'])[:3,:3].T)
    A = u @ vt
    C = np.array([[1,0,0],[0,0,1],[0,-1,0.]])  # world z-up/-Y-front to y-up/+Z-front
    rest = (heads-heads[0]) @ C.T
    # Max coordinate over 12 yawed REST references. No action-derived tuning.
    scale = max(np.abs(rest @ np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]).T).max()
                for a in np.arange(12)*np.pi/6)
    ref = (heads-heads[0]) @ A.T / scale
    local = np.tile(np.eye(3), (J,1,1)); local[0] = A @ C.T
    ref6 = local[:,:2,:].reshape(J,6)
    check, gr = fk(local[None],rest/scale,parents)
    error = float(np.abs(check[0]-ref).max())
    neutral_error = float(np.abs(A.T @ gr[0] @ C - np.eye(3)).max())
    assert error < 1e-6 and neutral_error < 1e-6
    assert np.linalg.det(A) > .999999 and np.linalg.det(C) == 1
    np.savez_compressed(OUT/'rig_input.npz',heads=heads,parents=parents,A=A,C=C,scale=scale,
                        rest=rest/scale,ref=ref,ref6=ref6,names=np.array(names))
    images, fps = frames(VIDEO)
    cropdir = OUT/'crops'; cropdir.mkdir(exist_ok=True)
    boxes = []
    for i, rgb in enumerate(images):
        # Saved video already has premultiplied black U2Net matte; alpha wasn't retained.
        # Retain dark interior via external silhouette fill, reject compression noise.
        mask = (rgb.max(-1)>24).astype(np.uint8)*255
        contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        mask[:] = 0
        cv2.drawContours(mask,[c for c in contours if cv2.contourArea(c)>200],-1,255,-1)
        image, box = crop_alpha(rgb,mask); image.save(cropdir/f'{i:04d}.png'); boxes.append(box)
    rgba = np.array(Image.open(OUT/'reference.png').convert('RGBA'))
    refim, refbox = crop_alpha(rgba[...,:3],rgba[...,3]); refim.save(OUT/'reference_crop.png')
    inputs = [RIG, VIDEO, ROOT/'experiments/out/salvage_goofy_fall/reference.mp4',
              OUT/'reference.png', cam_path, Path(__file__)]
    protocol = dict(hypothesis='A learned arbitrary-skeleton video-to-pose-to-rotation model recovers this fall better than sparse correspondence fitting.',
        workflow='novel-motion video reconstruction',character='Saved Salvage deckhand, conditioned SkinTokens rig; no new SkinTokens call',
        source='Exact saved 64-frame matted derivative of the accepted-for-agent-testing five-second AI fall',
        services='Local MPS MoCapAnything V2, DINOv2-large and T5-base; no fal, R-DMesh, SV4D or donor animation',
        budget='One full-sequence learned inference, no sweep or skin repair; inspect skeleton before mesh',
        gate='Visual step/reach/fall/prone finish and near/far limb identity. No 3D ground truth. Reject obvious action or articulation failure.',
        frames=len(images),fps=fps,duration=len(images)/fps,one_shot=True,root_trajectory='Unknown; deliberately root-relative',
        coordinate='Canonical (x,z,-y); reference pose in x-right/y-up/+z-toward-camera coordinates. Exact neutral FK and inverse conversion verified.',
        adapter_deviations=['Direct rig-data batch instead of FBX dataset preprocessing',
          'Saved U2Net black matte silhouette threshold24/external-fill instead of new BRIA alpha; dark silhouette interior retained',
          'Fresh transparent neutral render with same tracking material and camera',
          'Action-independent rest-yaw scale; reference-only memory; no donor motion',
          'Only root position static; no inferred static rotations from absence of calibration motion',
          'Local MPS float32 learned model and DINO (half precision fails saved-reference parity); original source-container timing retained',
          'offset_a is root-centered LOCAL offsets, matching upstream BVHReader; rest global positions retained separately for FK'],
        checks={'reference_fk_max_error':error,'neutral_delta_max_error':neutral_error,'joint_count':J,'global_scale':float(scale)},
        hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs})
    dump('protocol.json',protocol); dump('crops.json',dict(boxes=boxes,reference=refbox))
    # Contact sheet shows exact model-visible subject crops, not reprojected predictions.
    ids=[0,8,16,24,28,40,52,63]; sheet=Image.new('RGB',(4*256,2*256),'white')
    for k,i in enumerate(ids):
        sheet.paste(Image.open(cropdir/f'{i:04d}.png').resize((256,256)),((k%4)*256,(k//4)*256))
    sheet.save(OUT/'input_sheet.jpg')
    print(json.dumps(protocol['checks']), flush=True)


def features():
    import torch
    from transformers import AutoImageProcessor, Dinov2Model, T5EncoderModel, T5Tokenizer
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(6); torch.manual_seed(42)
    start=time.monotonic(); z=np.load(OUT/'rig_input.npz'); names=z['names'].tolist()
    # Use upstream auto-clean exactly; record the resulting strings (including collisions).
    from preprocess.build_species_info import auto_clean
    clean=[auto_clean(n) for n in names]
    tok=T5Tokenizer.from_pretrained(str(OUT/'models/t5'),local_files_only=True)
    enc=T5EncoderModel.from_pretrained(str(OUT/'models/t5'),local_files_only=True).to(device).eval()
    tokens=tok(clean,return_tensors='pt',padding=True).to(device)
    with torch.inference_mode():
        hidden=enc(**tokens).last_hidden_state
        mask=tokens['attention_mask'][...,None]
        embeds=((hidden*mask).sum(1)/mask.sum(1).clamp(min=1)).float().cpu().numpy()
    np.save(OUT/'joint_t5.npy',embeds); dump('joint_names.json',dict(zip(names,clean)))
    del enc,hidden,tokens; torch.mps.empty_cache() if device=='mps' else None
    print('T5 ready',time.monotonic()-start,flush=True)
    processor=AutoImageProcessor.from_pretrained(str(OUT/'models/dino'),local_files_only=True,use_fast=False)
    # Half precision on this MPS/transformers setup fails the official image-feature
    # parity control catastrophically, even though the motion network passes parity.
    dtype=torch.float32
    dino=Dinov2Model.from_pretrained(str(OUT/'models/dino'),local_files_only=True,torch_dtype=dtype).to(device).eval()
    paths=[OUT/'reference_crop.png']+sorted((OUT/'crops').glob('*.png')); result=[]
    with torch.inference_mode():
        for i in range(0,len(paths),4):
            pixels=processor(images=[Image.open(p).convert('RGB') for p in paths[i:i+4]],return_tensors='pt').pixel_values.to(device,dtype)
            result.append(dino(pixels).last_hidden_state.float().cpu().numpy())
            print('DINO',min(i+4,len(paths)),'/',len(paths),flush=True)
    data=np.concatenate(result); np.savez_compressed(OUT/'image_features.npz',reference=data[0],video=data[1:])
    dump('feature_execution.json',dict(device=device,dino_dtype=str(dtype),seconds=time.monotonic()-start,shape=list(data.shape)))


def predict(control=False):
    import torch,yaml
    from utils.config_utils import instantiate_from_config
    from utils.transforms3d import rotation_6d_to_matrix
    from preprocess.build_species_info import create_topology_edge_relations
    torch.set_num_threads(6); torch.manual_seed(42)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    z=np.load(OUT/'rig_input.npz'); f=np.load(OUT/'image_features.npz')
    J=len(z['parents']); T=16 if control else len(f['video']); M=150
    def pad(v,fill=0):
        a=np.full((M,)+v.shape[1:],fill,dtype=v.dtype); a[:J]=v; return a
    ref=pad(z['ref'].astype('float32')); rot=pad(z['ref6'].astype('float32'))
    edge,hop=create_topology_edge_relations(z['parents'])
    ancestor=np.zeros((M,M),bool)
    for j in range(J):
        p=j
        while p>=0: ancestor[j,p]=True; p=int(z['parents'][p])
    hp=np.full((M,M),5,np.int64); ep=np.full((M,M),4,np.int64)
    hp[:J,:J]=hop; ep[:J,:J]=edge
    static=np.zeros(M,bool); static[0]=True
    local_offsets=z['rest'].copy()
    for j,p in enumerate(z['parents']):
        if p>=0: local_offsets[j]-=z['rest'][p]
    values=dict(position=np.repeat(ref[None],T,0),ref_position=ref,joint_mask=np.arange(M)<J,
        ancestor_mask=ancestor,J_valid=np.int32(J),global_scale=np.float32(z['scale']),
        graph_hop=hp,graph_edge=ep,joint_t5embed=pad(np.load(OUT/'joint_t5.npy')),
        static_rot_joint_mask=np.zeros(M,bool),static_pos_joint_mask=static,
        memory_pose=ref[None],memory_rot6d=rot[None],rot6d_a=np.repeat(rot[None],T,0),ref_rot6d_a=rot,
        parent_a=pad(z['parents'].astype('int64'),-2),offset_a=pad(local_offsets.astype('float32')),
        image_embed=np.repeat(f['reference'][None],T,0) if control else f['video'],ref_image_embed=f['reference'])
    np.savez_compressed(OUT/('control_batch.npz' if control else 'batch.npz'),**values)
    batch={k:torch.as_tensor(np.array(v)[None],device=device) for k,v in values.items()};batch['species']=['Salvage']
    cfg=yaml.safe_load((UP/'examples/custom_rig/inference.yaml').read_text());cfg['model']['attention_kwargs']['seq_len']=T
    model=instantiate_from_config(cfg['model']).float()
    cp=torch.load(OUT/'models/weights/video2pos2rot_epoch60.pt',map_location='cpu',weights_only=True)
    state=cp['model'];state={k.removeprefix('module.'):v for k,v in state.items()}
    # Strict loading: no silently uninitialized/missing layers.
    model.load_state_dict(state,strict=True);del cp,state
    model=model.to(device).eval();start=time.monotonic()
    print('Inference starts',device,T,'frames',flush=True)
    with torch.inference_mode():
        result=model(batch,attention_kwargs=cfg['model']['attention_kwargs'],pose_source_mode='pred',stage_cb=lambda s:print(s,flush=True))
    pos=result['pred_position'][0,:,:J].cpu().numpy(); r6=result['pred_rot6d'][0,:,:J].cpu().numpy()
    if control:
        np.savez_compressed(OUT/'neutral_control.npz',position=pos,rot6d=r6)
        local=rotation_6d_to_matrix(torch.tensor(r6)).numpy();gp,_=fk(local,z['rest'],z['parents'])
        error=np.linalg.norm(pos-z['ref'],axis=-1)*float(z['scale'])
        report=dict(hypothesis='Failure may already occur on a known static neutral reference, before difficult action or occlusion.',
            input='16 exact repeats of the reference image features and known reference pose; no fall, no donor animation',
            frames=T,device=device,seconds=time.monotonic()-start,
            pose_joint_error_mean=float(error.mean()),pose_joint_error_max=float(error.max()),
            rotation_fk_joint_error_mean=float((np.linalg.norm(gp-z['ref'],axis=-1)*float(z['scale'])).mean()),
            known_reference_extent=float(np.ptp(z['ref'],axis=0).max()*z['scale']),
            predicted_extent=float(np.ptp(pos,axis=1).max()*z['scale']))
        dump('neutral_control.json',report);print(json.dumps(report),flush=True);return
    np.savez_compressed(OUT/'raw_prediction.npz',position=pos,rot6d=r6)
    local=rotation_6d_to_matrix(torch.tensor(r6)).numpy(); gp,gr=fk(local,z['rest'],z['parents'])
    world_pose=pos*float(z['scale'])@z['A'];world_fk=gp*float(z['scale'])@z['A']
    delta=z['A'].T@gr@z['C']
    np.savez_compressed(OUT/'converted.npz',world_pose=world_pose,world_fk=world_fk,R=delta,
                        t=world_fk+z['heads'][0]-z['heads'],local_rot=local)
    execution=dict(device=device,seconds=time.monotonic()-start,frames=T,joints=J,
        finite=bool(np.isfinite(pos).all() and np.isfinite(r6).all()),
        pose_vs_rotation_fk_mean=float(np.linalg.norm(world_pose-world_fk,axis=-1).mean()),
        pose_source=result['pose_source_info'],strict_checkpoint_load=True)
    dump('execution.json',execution);print(json.dumps(execution),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','features','predict','control'])
    parser.add_argument('--out',type=Path,default=OUT,help='Use a separate directory to preserve rejected trials; models/reference must be available there.')
    args=parser.parse_args();OUT=args.out.resolve();stage=args.stage
    predict(control=True) if stage=='control' else globals()[stage]()
