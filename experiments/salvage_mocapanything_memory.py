"""One inference-time pose/rotation memory trial with disjoint articulation tests."""
from pathlib import Path
import sys,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_mocapanything_upstream_controls import ORIGINAL,BASE,UP,RIG,sha
PREVIOUS=ROOT/'experiments/out/salvage_mocapanything_upstream_controls'
OUT=ROOT/'experiments/out/salvage_mocapanything_memory'
sys.path.insert(0,str(UP))
# Shoulder Y rotation L/R, elbow flexion L/R, thigh forward flexion L/R, knee L/R.
CALIBRATION=[(35,55,25,65,15,-10,30,55),(-20,-10,70,110,20,20,45,80),
             (55,40,35,50,45,30,100,85),(-55,15,15,100,60,-20,40,120)]
ORIENTATIONS=[(-60,0),(0,0),(60,0),(0,60)]  # world yaw, forward pitch; excludes test 40/90 pitch


def dump(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


def prepare():
    import torch
    from scipy.spatial.transform import Rotation
    from animagic.rig import load_rig
    from animagic.stages.fit import build_bvh
    from animagic import bvh
    from experiments.salvage_mocapanything_kinematic import fk as world_fk
    from experiments.salvage_mocapanything import fk as canonical_fk
    from experiments.salvage_mocapanything_hinges import anatomy
    assert not OUT.exists(),'Preserve the prior trial; no overwrite or automatic sweep'
    OUT.mkdir();rig=load_rig(RIG);z=np.load(BASE/'rig_input.npz');axes,_=anatomy(rig)
    A=np.load(PREVIOUS/'candidate/controls.npz')['view_A'][1];C=z['C'];J=rig.n_bones
    rot=lambda axis,deg:Rotation.from_rotvec(np.asarray(axis)*np.deg2rad(deg)).as_matrix()
    poses=[np.tile(np.eye(3),(J,1,1))];labels=['existing_neutral_reference']
    for i,config in enumerate(CALIBRATION):
        for yaw,pitch in ORIENTATIONS:
            local=np.tile(np.eye(3),(J,1,1));local[0]=rot([0,0,1],yaw)@rot([1,0,0],pitch)
            sl,sr,el,er,hl,hr,kl,kr=config
            for joint,axis,angle in [(13,[0,1,0],sl),(19,[0,-1,0],sr),(14,axes[2],el),(20,axes[3],er),
                                      (1,[-1,0,0],hl),(5,[-1,0,0],hr),(2,axes[0],kl),(6,axes[1],kr)]:
                local[joint]=rot(axis,angle)
            poses.append(local);labels.append(f'calibration_{i+1}_yaw{yaw}_pitch{pitch}')
    local=np.stack(poses);p,g=world_fk(torch.tensor(local),torch.tensor(rig.heads),rig.parents);p=p.numpy();g=g.numpy()
    memory_pose=(p-rig.heads[0])@A.T/float(z['scale'])
    memory_local=C@local@C.T;memory_local[:,0]=A@local[:,0]@C.T
    memory_rot6d=memory_local[...,:2,:].reshape(len(local),J,6)
    cp,cg=canonical_fk(memory_local,z['rest'],rig.parents)
    error=float(abs(cp-memory_pose).max());assert error<1e-8
    bv=build_bvh(rig,g,p-rig.heads,12.8);bvh.write(bv,OUT/'calibration_control.bvh')
    read=bvh.load(OUT/'calibration_control.bvh');bp,_=bvh.forward_kinematics(read)
    be=float(abs(bp[:,[read.index(n) for n in rig.bone_names]]-p).max());assert be<1e-5
    np.savez_compressed(OUT/'library.npz',memory_pose=memory_pose,memory_rot6d=memory_rot6d,position=p,R=g,
                        local=local,canonical_local=memory_local,labels=labels,A=A)
    # Check exclusion after constructing the bank from the fixed angle table.
    known=np.load(PREVIOUS/'known_poses.npz');viewA=np.load(PREVIOUS/'candidate/controls.npz')['view_A']
    split=[]
    for vi,view in enumerate(['side','three_quarter']):
        for pi,label in enumerate(known['labels']):
            gt=(known['position'][pi]-rig.heads[0])@viewA[vi].T/float(z['scale'])
            distances=np.linalg.norm((memory_pose-gt)*z['scale'],axis=-1).mean(1)
            relative=(viewA[vi]@known['R'][pi,0]@C.T)@(A@g[:,0]@C.T).transpose(0,2,1)
            rootangles=Rotation.from_matrix(relative).magnitude()*180/np.pi
            articulated=pi!=0;unseen_orientation=pi in [4,5]
            if articulated:assert distances.min()>1e-3
            if unseen_orientation:assert rootangles.min()>1.
            split.append(dict(view=view,pose=str(label),held_out_articulation=articulated,
                held_out_root_orientation=unseen_orientation,min_memory_joint_mpjpe=float(distances.min()),
                min_memory_root_geodesic_deg=float(rootangles.min()),nearest_memory=int(distances.argmin())))
    dump('split_audit.json',dict(rows=split,canonical_memory_fk_error=error,bvh_roundtrip_error=be,
        scope='Ten non-neutral poses are absent from the bank. Forward/prone in both views additionally have unseen root orientations. Neutral cases are identity diagnostics.'))
    paths=[RIG,BASE/'rig_input.npz',PREVIOUS/'known_poses.npz',PREVIOUS/'candidate/controls.npz',
           PREVIOUS/'candidate/fall_batch.npz',PREVIOUS/'candidate/converted.npz',PREVIOUS/'control_features.npz',
           ORIGINAL/'models/weights/video2pos2rot_epoch60.pt',UP/'models/v2/pose2rot/model.py',
           UP/'examples/custom_rig/inference.yaml',Path(__file__),OUT/'library.npz']
    dump('protocol.json',dict(workflow='Novel-motion video reconstruction; GPU inference-time rotation conditioning',
        hypothesis='Add exact character-specific pose/rotation examples to the supported memory input to improve rotation recovery on unseen articulations.',
        budget='One 17-entry memory bank, no tuning. Twelve exact-joint baseline/bank pairs, twelve saved-video-joint bank tests plus one baseline parity check, one complete saved-fall forward pass.',
        baseline='Previous three-quarter reference candidate; one neutral memory entry',
        candidate='Same reference, image features, topology, semantics, scale, offsets and checkpoint; change only memory_pose and memory_rot6d.',
        calibration=dict(angles=CALIBRATION,orientations=ORIENTATIONS,entries=17,source='Deterministic rig articulation; no recovered motion, donor action or evaluation poses copied into memory'),
        evaluation='Six saved known rendered poses x two views; neutral diagnostics excluded from primary mean. Four forward/prone cases also exclude calibration root orientations.',
        gate='Report exact-joint and predicted-joint FK error separately, all regional/case regressions, root orientation and source/orthogonal fall views. No numeric score approves delivery.',
        services='Local MPS float32 MoCapAnything inference; reuse saved DINO embeddings. Blender calibration controls. No training, remote pod, new SkinTokens, new AI video or downstream fit.',
        observed=['Exact rig hierarchy and calibration transforms; saved rendered evaluation targets'],
        inferred=['Calibration pose and twist choices specific to this rig; AI-video joints and depth remain learned estimates'],
        unknown=['True fall joints, root travel, contact, skin readiness and dynamic generalization'],
        hashes={str(path.relative_to(ROOT)):sha(path) for path in paths}))


def setup():
    import torch,yaml
    from utils.config_utils import instantiate_from_config
    protocol=json.loads((OUT/'protocol.json').read_text())
    for path,digest in protocol['hashes'].items():assert sha(ROOT/path)==digest,path
    torch.set_num_threads(6);torch.manual_seed(42)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    cfg=yaml.safe_load((UP/'examples/custom_rig/inference.yaml').read_text());model=instantiate_from_config(cfg['model']).float()
    cp=torch.load(ORIGINAL/'models/weights/video2pos2rot_epoch60.pt',map_location='cpu',weights_only=True)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in cp['model'].items()},strict=True);del cp
    model=model.to(device).eval();assert model.pos2rot.num_memory is None
    return torch,device,cfg,model


def batch(device,frames=16,bank=False):
    import torch
    values=dict(np.load(PREVIOUS/'candidate/fall_batch.npz'))
    for key in ['position','rot6d_a','image_embed']:values[key]=np.repeat(values[key][:1],frames,axis=0)
    if bank:
        lib=np.load(OUT/'library.npz');J=lib['memory_pose'].shape[1]
        for key,dim in [('memory_pose',3),('memory_rot6d',6)]:
            values[key]=np.zeros((17,150,dim),np.float32);values[key][:,:J]=lib[key]
    return {k:torch.as_tensor(np.array(v)[None],device=device) for k,v in values.items()},values


def decode(r6):
    import torch
    from utils.transforms3d import rotation_6d_to_matrix
    from experiments.salvage_mocapanything import fk
    z=np.load(BASE/'rig_input.npz');local=rotation_6d_to_matrix(torch.tensor(r6)).numpy()
    p,g=fk(local,z['rest'],z['parents'])
    return p*float(z['scale']),g,local


def oracle():
    assert not (OUT/'oracle.npz').exists()
    torch,device,cfg,model=setup();z=np.load(BASE/'rig_input.npz');J=len(z['parents'])
    source=np.load(PREVIOUS/'candidate/controls.npz');truth=source['truth'];outputs=[];rotations=[];counts=[]
    def hook(module,args,kwargs):counts.append(int(kwargs['memory_pose'].shape[1]))
    handle=model.pos2rot.memory_encoder.register_forward_pre_hook(hook,with_kwargs=True)
    start=time.monotonic()
    for bank in [False,True]:
        b,_=batch(device,bank=bank);poses=[];rots=[]
        for k in range(len(truth)):
            override=np.zeros((16,150,3),np.float32);override[:,:J]=truth[k]/z['scale']
            with torch.inference_mode():r=model.pos2rot(b,pose_override=torch.tensor(override[None],device=device))
            r6=r['pred_rot6d'][0,:,:J].cpu().numpy();p,g,local=decode(r6);poses.append(p);rots.append(r6)
            print('exact joints',bank,k,float(np.linalg.norm(p-truth[k],axis=-1).mean()),flush=True)
        outputs.append(poses);rotations.append(rots)
    handle.remove();assert counts==[1]*12+[17]*12
    np.savez_compressed(OUT/'oracle.npz',before=outputs[0],after=outputs[1],rot6d_before=rotations[0],rot6d_after=rotations[1],truth=truth)
    dump('oracle_execution.json',dict(device=device,precision='float32',seconds=time.monotonic()-start,actual_memory_entries=counts,
        inputs='Exact held-out joints; no image-stage or cleanup error mixed into this comparison'))


def predict():
    assert (OUT/'oracle.npz').exists() and not (OUT/'converted.npz').exists()
    torch,device,cfg,model=setup();z=np.load(BASE/'rig_input.npz');J=len(z['parents'])
    source=np.load(PREVIOUS/'candidate/controls.npz');b,values=batch(device,bank=True);outputs=[];rotations=[];counts=[]
    def hook(module,args,kwargs):counts.append(int(kwargs['memory_pose'].shape[1]))
    handle=model.pos2rot.memory_encoder.register_forward_pre_hook(hook,with_kwargs=True)
    start=time.monotonic()
    for k,pose in enumerate(source['position']):
        override=np.zeros((16,150,3),np.float32);override[:,:J]=pose/z['scale']
        with torch.inference_mode():r=model.pos2rot(b,pose_override=torch.tensor(override[None],device=device))
        r6=r['pred_rot6d'][0,:,:J].cpu().numpy();p,g,local=decode(r6);outputs.append(p);rotations.append(r6)
        print('predicted joints',k,float(np.linalg.norm(p-source['truth'][k],axis=-1).mean()),flush=True)
    # Validate replay equivalence against one saved baseline before interpreting gains.
    bb,_=batch(device,bank=False);override=np.zeros((16,150,3),np.float32);override[:,:J]=source['position'][0]/z['scale']
    with torch.inference_mode():rr=model.pos2rot(bb,pose_override=torch.tensor(override[None],device=device))
    parity=float(abs(decode(rr['pred_rot6d'][0,:,:J].cpu().numpy())[0]-source['fk'][0]).max());assert parity<1e-5
    np.savez_compressed(OUT/'predicted_controls.npz',before=source['fk'],after=outputs,position=source['position'],
                        rot6d_after=rotations,truth=source['truth'])
    # One full video-to-position-to-rotation run; only the memory fields change.
    values=dict(np.load(PREVIOUS/'candidate/fall_batch.npz'));_,bankvalues=batch(device,bank=True)
    for k in ['memory_pose','memory_rot6d']:values[k]=bankvalues[k]
    b={k:torch.as_tensor(np.array(v)[None],device=device) for k,v in values.items()};b['species']=['Salvage']
    attention=dict(cfg['model']['attention_kwargs'],seq_len=64)
    with torch.inference_mode():result=model(b,attention_kwargs=attention,pose_source_mode='pred')
    pos=result['pred_position'][0,:,:J].cpu().numpy();r6=result['pred_rot6d'][0,:,:J].cpu().numpy()
    p,g,local=decode(r6);wp=p@z['A'];world=pos*z['scale']@z['A'];R=z['A'].T@g@z['C']
    np.savez_compressed(OUT/'fall_batch.npz',**values);np.savez_compressed(OUT/'raw_prediction.npz',position=pos,rot6d=r6)
    np.savez_compressed(OUT/'converted.npz',world_pose=world,world_fk=wp,R=R,t=wp+z['heads'][0]-z['heads'],local_rot=local)
    old=np.load(PREVIOUS/'candidate/converted.npz');change=float(abs(world-old['world_pose']).max());assert change<1e-6
    handle.remove();assert counts==[17]*12+[1,17]
    dump('prediction_execution.json',dict(device=device,precision='float32',seconds=time.monotonic()-start,
        baseline_replay_max_error=parity,raw_video_joint_max_change=change,actual_memory_entries=counts,
        fall_frames=64,fall_fps=12.8,strict_checkpoint_load=True,pose_source='pred',
        scope='New GPU rotation inference, same image-to-joint predictions; no downstream fitting'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','oracle','predict'])
    globals()[parser.parse_args().stage]()
