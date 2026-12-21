"""Audit exact and noisy joint decoding, including surface errors and regressions."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
import torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_geometric_decoder import OUT,PREVIOUS,BASE,RIG,profile,vertices,dump,sha
from animagic.pose_decode import decode_joints
from animagic.rig import load_rig
from experiments.salvage_mocapanything_kinematic import initialize,fk


def rot6d(r):
    a=r[...,:3];b=r[...,3:];a=a/np.linalg.norm(a,axis=-1,keepdims=True)
    b=b-(a*b).sum(-1,keepdims=True)*a;b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.stack([a,b,np.cross(a,b)],axis=-2)


def main():
    rig=load_rig(RIG);h=profile(rig);known=np.load(OUT/'known_controls.npz');controls=np.load(OUT/'inferred_controls.npz')
    regions=dict(all=list(range(rig.n_bones)),torso_head=[0,9,10,11,16,17],left_arm=[12,13,14,15],right_arm=[18,19,20,21],left_leg=[1,2,3,4],right_leg=[5,6,7,8])
    ids=[i for i in range(12) if i%6]
    metrics={}
    old_local=initialize(rig.heads,rig.parents,known['target'][:6])
    kp,kr=fk(torch.tensor(old_local),torch.tensor(rig.heads),rig.parents)
    kv=vertices(rig,kp.numpy(),kr.numpy());ke=np.linalg.norm(kv-known['truth_vertices'][:6],axis=-1)
    ka=Rotation.from_matrix((kr.numpy()@known['truth_R'][:6].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude()*180/np.pi
    metrics['known_prototype']=dict(rotation_max_deg=float(ka.max()),mesh_mean=float(ke.mean()),mesh_max=float(ke.max()))
    for name in ['learned','prototype','decoded']:
        error=np.linalg.norm(controls[name]-controls['truth'][:,None],axis=-1)
        metrics[name]=dict(heldout_mean=float(error[ids].mean()),heldout_p95=float(np.percentile(error[ids],95)),
            per_case=error.mean((1,2)).tolist(),regions={n:float(error[ids][:,:,j].mean()) for n,j in regions.items()})
    source=np.load(PREVIOUS/'candidate/controls.npz');C=np.load(BASE/'rig_input.npz')['C'];meshrows=[]
    # Deterministic replay of the frozen decoder to measure transforms not retained in the compact control file.
    for k,target in enumerate(source['position']):
        A=source['view_A'][k//6];world=target@A+rig.heads[0]
        d=decode_joints(rig.heads,rig.parents,world,h)
        pp,pr=fk(torch.tensor(initialize(rig.heads,rig.parents,world)),torch.tensor(rig.heads),rig.parents)
        local=rot6d(source['rot6d'][k]);g=np.empty_like(local)
        for j,parent in enumerate(rig.parents):g[:,j]=local[:,j] if parent<0 else g[:,parent]@local[:,j]
        learnedR=A.T@g@C;learnedp=source['fk'][k]@A+rig.heads[0]
        gt=known['truth_vertices'][k%6];row=dict(case=k)
        for name,p,R in [('learned',learnedp,learnedR),('prototype',pp.numpy(),pr.numpy()),('decoded',d['position'],d['R'])]:
            v=vertices(rig,p,R);err=np.linalg.norm(v-gt,axis=-1)
            # Surface identity is the frozen rig vertex order, not nearest-neighbour rematching.
            row[name]=dict(mesh_mean=float(err.mean()),mesh_p95=float(np.percentile(err,95)),mesh_max=float(err.max()),
                regions={n:float(err[:,np.isin(rig.weights.argmax(1),j)].mean()) for n,j in regions.items() if np.isin(rig.weights.argmax(1),j).any()})
        meshrows.append(row)
    metrics['mesh_controls']=dict(rows=meshrows,heldout_means={n:float(np.mean([meshrows[k][n]['mesh_mean'] for k in ids])) for n in ['learned','prototype','decoded']},
        scope='Same frozen binding against known authored surface; skin-weight regions are inferred, not anatomical ground truth.')
    z=np.load(OUT/'fall.npz');p=z['position'];R=z['R'];angles=z['hinge_angles']
    lengths=np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]],axis=-1)
    lengtherror=float(abs(np.linalg.norm(p[:,1:]-p[:,rig.parents[1:]],axis=-1)-lengths).max());assert lengtherror<1e-8
    ortho=float(abs(R.swapaxes(-1,-2)@R-np.eye(3)).max());assert ortho<1e-8
    assert np.isfinite(p).all() and np.isfinite(R).all() and not z['missing_direction'].any()
    for spec in h:
        a=np.rad2deg(angles[:,spec.joint]);assert a.min()>=spec.limits_deg[0]-1e-7 and a.max()<=spec.limits_deg[1]+1e-7
    def motion_report(key):
        return dict(agreement_to_inferred_joints=float(np.linalg.norm(z[key]-z['target'],axis=-1).mean()),
            joint_acceleration=float(np.linalg.norm(np.diff(z[key],n=2,axis=0)*12.8**2,axis=-1).mean()))
    metrics['fall']=dict(learned=motion_report('learned_position'),prototype=motion_report('prototype_position'),decoded=motion_report('position'),
        prototype_joint_change_mean=float(np.linalg.norm(p-z['prototype_position'],axis=-1).mean()),
        prototype_rotation_change_mean_deg=float(Rotation.from_matrix((R@z['prototype_R'].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude().mean()*180/np.pi),
        length_max_error=lengtherror,orthogonality_max=ortho,
        limitation='No known fall truth; angles/head directions cannot establish floor contact or recover unobserved hand/head rotations.')
    dump('comparison_metrics.json',metrics)
    protocol=json.loads((OUT/'protocol.json').read_text());assert all(sha(ROOT/path)==digest for path,digest in protocol['hashes'].items())
    blender=json.loads((OUT/'blender_control_audit.json').read_text());assert max(r['blender_mesh_max'] for r in blender['checks'] if not r['unobserved_wrist_control'])<1e-5
    previews={}
    for name in ['mesh_comparison.mp4','mesh_comparison_slow.mp4','skeleton_comparison.mp4','skeleton_comparison_slow.mp4']:
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=duration,r_frame_rate,nb_read_frames','-of','json',str(OUT/name)]))['streams'][0]
        if '_slow' not in name:assert info['nb_read_frames']=='64' and float(info['duration'])==5.
        previews[name]=info
    dump('validation.json',dict(technical_status='passed',frozen_hashes_verified=True,rotations_and_lengths_valid=True,
        known_blender_mesh_max=max(r['blender_mesh_max'] for r in blender['checks'] if not r['unobserved_wrist_control']),
        wrist_twist_remains_unobserved=True,previews=previews,scope='Diagnostic candidate, not whole-workflow or skin approval'))
    print('Held-out joint errors:',{n:metrics[n]['heldout_mean'] for n in ['learned','prototype','decoded']})
    print('Held-out mesh errors:',metrics['mesh_controls']['heldout_means'])
    print('Fall:',json.dumps(metrics['fall'],indent=2))


if __name__=='__main__':main()
