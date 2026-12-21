"""Bounded replacement of learned rotations, tested against frozen known poses."""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.pose_decode import Hinge,decode_joints
from animagic.rig import load_rig
from animagic.stages.fit import lbs,build_bvh
from animagic import bvh
from experiments.salvage_mocapanything_upstream_controls import BASE,RIG,sha
from experiments.salvage_mocapanything_hinges import anatomy,CHAINS
from experiments.salvage_mocapanything_kinematic import initialize,fk
PREVIOUS=ROOT/'experiments/out/salvage_mocapanything_upstream_controls'
OUT=ROOT/'experiments/out/salvage_geometric_decoder'


def dump(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


def profile(rig):
    axes,limits=anatomy(rig)
    return [Hinge(a,b,c,tuple(axes[k]),(0,float(np.rad2deg(limits[k])))) for k,(a,b,c) in enumerate(CHAINS)]


def vertices(rig,p,R):
    return np.stack([lbs(rig.verts_arm,rig.weights,rig.heads,r,position-rig.heads) for position,r in zip(p,R)])


def controls():
    assert not OUT.exists(),'Preserve existing experiment outputs'
    OUT.mkdir();rig=load_rig(RIG);hinges=profile(rig)
    paths=[RIG,ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb',PREVIOUS/'known_poses.npz',
           PREVIOUS/'candidate/controls.npz',PREVIOUS/'candidate/converted.npz',BASE/'rig_input.npz',
           ROOT/'animagic/pose_decode.py',ROOT/'tests/test_pose_decode.py',Path(__file__)]
    dump('protocol.json',dict(workflow='Novel-motion video reconstruction; opt-in geometric replacement for learned rotation stage',
        hypothesis='Use validated anatomical bend planes to recover upper-limb roll while retaining physical lengths; pass known pose/mesh controls before interpreting video output.',
        budget='One decoder configuration, no optimizer or parameter sweep. Six saved known poses plus one deliberately unobservable hand-twist control, twelve saved predicted-joint cases, one fall decode.',
        inputs='Same conditioned SkinTokens deckhand and three-quarter-reference MoCapAnything joint predictions',
        baselines=['Frozen learned rotations from the three-quarter-reference candidate','Existing minimum-swing direction prototype on identical joint inputs'],
        hinges=[dict(upper=h.upper,joint=h.joint,end=h.end,axis=h.axis,limits_deg=h.limits_deg) for h in hinges],
        plane_epsilon=float(np.sin(np.deg2rad(5))),
        services='Local NumPy/SciPy decoding and Blender renders only. Reuse GPU joint predictions; no learned inference, skin changes, donor motion or endpoint fit.',
        gates='Known six-pose joint reconstruction <1e-6 rig units; report rotation and actual posed-mesh errors separately. Report missing/weak directions and unobserved leaf orientations. All video regional regressions and both views remain review requirements.',
        observed=['Exact rig heads/hierarchy, known authored control transforms and frozen predicted joints'],
        inferred=['Anatomical hinge axes and bounds','Reference leaf local orientation','Parent/prior-frame roll for weak bend planes','All video joints and depth remain inferred'],
        unknown=['Hand/toe/head local orientation not recoverable from leaf positions','True hidden fall motion, contacts, world root trajectory, skin readiness'],
        hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}))
    z=np.load(PREVIOUS/'known_poses.npz');target=z['position'].copy();truthR=z['R'].copy();labels=z['labels'].tolist()
    # Negative observability control: rotating a leaf changes skin, but no supplied joint center.
    target=np.concatenate([target,target[2:3]]);extra=truthR[2].copy()
    axis=rig.heads[15]-rig.heads[14];axis/=np.linalg.norm(axis)
    extra[15]=extra[15]@Rotation.from_rotvec(axis*np.deg2rad(45)).as_matrix()
    truthR=np.concatenate([truthR,extra[None]]);labels.append('unobserved_left_hand_twist')
    decoded=[decode_joints(rig.heads,rig.parents,p[None],hinges) for p in target]
    p=np.concatenate([r['position'] for r in decoded]);R=np.concatenate([r['R'] for r in decoded])
    gtverts=vertices(rig,target,truthR);newverts=vertices(rig,p,R)
    error=np.linalg.norm(newverts-gtverts,axis=-1)
    angle=Rotation.from_matrix((R@truthR.swapaxes(-1,-2)).reshape(-1,3,3)).magnitude().reshape(len(p),-1)*180/np.pi
    poserror=np.linalg.norm(p-target,axis=-1);assert poserror[:6].max()<1e-6
    np.savez_compressed(OUT/'known_controls.npz',position=p,R=R,target=target,truth_R=truthR,labels=labels,
                        decoded_vertices=newverts,truth_vertices=gtverts)
    dump('known_metrics.json',dict(rows=[dict(pose=label,joint_max=float(poserror[i].max()),rotation_max_deg=float(angle[i].max()),
         mesh_mean=float(error[i].mean()),mesh_max=float(error[i].max()),
         status='unobserved_leaf_orientation_expected_mismatch' if i==6 else 'known_articulation_control') for i,label in enumerate(labels)],
         scope='Same saved binding on authored vs decoded transforms; matching these does not qualify existing skin deformation.',
         unobserved_leaf_joints=[rig.bone_names[j] for j in decoded[0]['unobserved_leaf_joints']]))
    print((OUT/'known_metrics.json').read_text())


def fall():
    import torch
    assert (OUT/'known_controls.npz').exists() and not (OUT/'fall.npz').exists()
    protocol=json.loads((OUT/'protocol.json').read_text())
    for path,digest in protocol['hashes'].items():assert sha(ROOT/path)==digest,path
    rig=load_rig(RIG);hinges=profile(rig);z=np.load(PREVIOUS/'candidate/controls.npz')
    A=z['view_A'];learned=z['fk'];case_results=[];prototypes=[];rows=[]
    labels=np.load(PREVIOUS/'known_poses.npz')['labels']
    for k,pos in enumerate(z['position']):
        view=k//6;world=pos@A[view]+rig.heads[0]
        d=decode_joints(rig.heads,rig.parents,world,hinges)
        local=initialize(rig.heads,rig.parents,world);pp,pr=fk(torch.tensor(local),torch.tensor(rig.heads),rig.parents)
        truth=z['truth'][k];new=(d['position']-rig.heads[0])@A[view].T
        proto=(pp.numpy()-rig.heads[0])@A[view].T;case_results.append(new);prototypes.append(proto)
        rows.append(dict(view=['side','three_quarter'][view],pose=str(labels[k%6]),learned=float(np.linalg.norm(learned[k]-truth,axis=-1).mean()),
             prototype=float(np.linalg.norm(proto-truth,axis=-1).mean()),decoder=float(np.linalg.norm(new-truth,axis=-1).mean()),
             weak_plane_count=int(d['weak_bend_plane'].sum()),constraint_cosine_residual_max=float(d['hinge_cosine_residual'].max())))
    np.savez_compressed(OUT/'inferred_controls.npz',learned=learned,prototype=prototypes,decoded=case_results,truth=z['truth'])
    dump('inferred_metrics.json',dict(rows=rows,scope='Known rendered truth, using frozen video-to-joint predictions. Decoder cannot correct their unobserved depth.'))
    old=np.load(PREVIOUS/'candidate/converted.npz');target=old['world_pose']+rig.heads[0];start=time.monotonic()
    d=decode_joints(rig.heads,rig.parents,target,hinges);duration=time.monotonic()-start
    proto=initialize(rig.heads,rig.parents,target);pp,pr=fk(torch.tensor(proto),torch.tensor(rig.heads),rig.parents)
    np.savez_compressed(OUT/'fall.npz',**d,target=target,fps=12.8,prototype_position=pp.numpy(),prototype_R=pr.numpy(),
                        learned_position=old['world_fk']+rig.heads[0],learned_R=old['R'])
    bvh.write(build_bvh(rig,d['R'],d['position']-rig.heads,12.8),OUT/'diagnostic_fall.bvh')
    bv=bvh.load(OUT/'diagnostic_fall.bvh');bp,_=bvh.forward_kinematics(bv)
    roundtrip=float(abs(bp[:,[bv.index(n) for n in rig.bone_names]]-d['position']).max());assert roundtrip<1e-5
    dump('fall_execution.json',dict(seconds=duration,frames=64,fps=12.8,bvh_roundtrip_max=roundtrip,
        weak_plane_frames=np.flatnonzero(d['weak_bend_plane'].any(1)).tolist(),missing_direction_frames=np.flatnonzero(d['missing_direction'].any(1)).tolist(),
        hinge_conflict_frames=np.flatnonzero((d['hinge_cosine_residual']>1e-5).any(1)).tolist(),
        leaf_orientations='Inherited reference-local identity, not measured',services='CPU geometric conversion; no GPU/model inference'))
    print(json.dumps(rows,indent=2));print((OUT/'fall_execution.json').read_text())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['controls','fall'])
    globals()[parser.parse_args().stage]()
