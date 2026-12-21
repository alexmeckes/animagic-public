"""Frozen per-joint neutral bias correction before geometric decoding; no fitting sweep."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.pose_decode import decode_joints
from experiments.salvage_goofy_fall import sha,dump

OUT=ROOT/'experiments/out/salvage_reference_consistency'
CHAR=ROOT/'runs/salvage-conditioned-tumble'
CONTROL=ROOT/'experiments/out/salvage_mocapanything_upstream_controls'
LABELS=['neutral','arms_lowered','elbow_bends','left_step','forward_reach','prone_reach']


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    neutral_stages=json.loads((ROOT/'experiments/out/salvage_neutral_recovery/stages.json').read_text())
    walk_stages=json.loads((ROOT/'experiments/out/salvage_walk_first/stages.json').read_text())
    paths=[Path(__file__),ROOT/'animagic/pose_decode.py',CHAR/'rig/rig_data.npz',CHAR/'rig/rigged.glb',Path(neutral_stages['decode']['motion']),Path(walk_stages['decode']['motion']),CONTROL/'candidate/controls.npz',CONTROL/'known_poses.npz',CONTROL/'cameras.json']
    protocol=dict(hypothesis='A fixed per-joint neutral prediction bias explains part of the slump and transfers to articulated poses without freezing motion.',
        stage='Saved image-to-joint output -> reference bias subtraction -> unchanged geometric decoder -> actual skin. No neural model update or production integration.',
        formula='corrected(t,j) = predicted(t,j) - mean(predicted_neutral(calibration_frames,j)) + true_neutral(j), all in common armature axes.',
        budget='One deterministic correction. No parameter sweep, new video, GPU prediction, skin change, pose repair or contact cleanup.',
        split='Current neutral: first32/64 frames calibrate, last32 evaluate. Transfer to saved walk. Articulated cohort: first8/16 neutral frames per view calibrate; last8 neutral evaluate; all five non-neutral poses per view excluded from calibration.',
        assumptions='Additive pose-independent bias within a camera/rig/conditioning cohort. Calibrate separately for side and three-quarter controls; no unseen-camera generalization claim.',
        cohort_limits='Saved articulated controls use exact-alpha crops and a prior 16-frame runner; current neutral/walk use integrated RMBG and64frames. Each cohort uses its own matching neutral calibration. These are evidence for the same method, not identical end-to-end inputs.',
        metrics='Known-pose raw/decoded joint error, corresponding mesh error, head rotation, per-region and per-case regressions, finite-difference preservation of raw motion. Walk posture, contacts, strain, both views; no unknown-source accuracy claims.',
        decision='Reject default promotion if articulated mesh/source fidelity regresses. Neutral improvement alone is insufficient.',
        hashes={str(p.relative_to(ROOT)):sha(p) for p in paths})
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:dump(p,protocol)
    assert not (OUT/'metrics.json').exists(),'Preserve completed trial'
    r=load_rig(CHAR/'rig/rig_data.npz');coeff=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);floor=float(r.verts_arm[:,2].min());dom=r.weights.argmax(1)
    regions=dict(torso_head=[0,9,10,11,16,17],left_arm=[12,13,14,15],right_arm=[18,19,20,21],left_leg=[1,2,3,4],right_leg=[5,6,7,8])
    def mesh(p,R):return np.einsum('tjab,njb->tna',R,coeff)+np.einsum('nj,tja->tna',r.weights,p)
    report={};cases=[]
    def trial(name,pred,bias,truth=None,truth_R=None,eval_start=0,fps=12.8):
        corrected=pred-bias
        delta=float(abs(np.diff(corrected,axis=0)-np.diff(pred,axis=0)).max())
        assert delta<1e-12,'Correction must preserve raw temporal differences'
        row=dict(raw_difference_preservation_error=delta,eval_start=eval_start)
        for variant,points in [('baseline',pred),('corrected',corrected)]:
            dec=decode_joints(r.heads,r.parents,points);P,R=dec['position'],dec['R'];v=mesh(P,R)
            path=OUT/(name+'-'+variant+'.npz');np.savez_compressed(path,position=P,R=R,fps=fps,inferred_position=points)
            data=dict(head_rotation_from_rest_deg_mean=float(np.degrees(Rotation.from_matrix(R[:,17]).magnitude()).mean()),
                feet={side:dict(min_height=float((v[:,np.isin(dom,joints),2]-floor).min()),max_penetration=float(np.maximum(0,floor-v[:,np.isin(dom,joints),2]).max())) for side,joints in [('left',[3,4]),('right',[7,8])]},
                raw_static_range_max=float(np.linalg.norm(np.ptp(points,axis=0),axis=-1).max()),
                decoded_static_range_max=float(np.linalg.norm(np.ptp(P,axis=0),axis=-1).max()))
            if truth is not None:
                tr=np.broadcast_to(truth,P.shape);rr=np.broadcast_to(truth_R,R.shape);target_v=mesh(tr,rr)
                rawerr=np.linalg.norm(points[eval_start:]-tr[eval_start:],axis=-1);pe=np.linalg.norm(P[eval_start:]-tr[eval_start:],axis=-1);ve=np.linalg.norm(v[eval_start:]-target_v[eval_start:],axis=-1)
                data.update(raw_joint_mean=float(rawerr.mean()),decoded_joint_mean=float(pe.mean()),decoded_joint_max=float(pe.max()),mesh_mean=float(ve.mean()),mesh_max=float(ve.max()),
                    regions={n:dict(joint_mean=float(pe[:,ids].mean()),mesh_mean=float(ve[:,np.isin(dom,ids)].mean())) for n,ids in regions.items()})
                np.savez_compressed(OUT/(name+'-truth.npz'),position=tr,R=rr,fps=fps)
            row[variant]=data
        report[name]=row;cases.append(name)
    nz=np.load(neutral_stages['decode']['motion']);wp=np.load(walk_stages['decode']['motion'])['inferred_position']
    bias=nz['inferred_position'][:32].mean(0)-r.heads
    np.save(OUT/'current-neutral-bias.npy',bias)
    trial('neutral',nz['inferred_position'],bias,r.heads,np.tile(np.eye(3),(r.n_bones,1,1)),32)
    trial('walk',wp,bias)
    controls=np.load(CONTROL/'candidate/controls.npz');known=np.load(CONTROL/'known_poses.npz')
    for vi,view in enumerate(['side','three_quarter']):
        points=controls['position'][vi*6:(vi+1)*6]@controls['view_A'][vi]+r.heads[0]
        assert np.allclose(controls['truth'][vi*6:(vi+1)*6]@controls['view_A'][vi]+r.heads[0],known['position'],atol=1e-7)
        bias=points[0,:8].mean(0)-known['position'][0];np.save(OUT/(view+'-bias.npy'),bias)
        for pi,label in enumerate(LABELS):trial(view+'-'+label,points[pi],bias,known['position'][pi],known['R'][pi],8 if pi==0 else 0,16)
    held=[name for name in cases if any(name.endswith('-'+x) for x in LABELS[1:])]
    summary={variant:{key:float(np.mean([report[n][variant][key] for n in held])) for key in ['raw_joint_mean','decoded_joint_mean','mesh_mean','mesh_max']} for variant in ['baseline','corrected']}
    summary['regressing_joint_cases']=[n for n in held if report[n]['corrected']['decoded_joint_mean']>report[n]['baseline']['decoded_joint_mean']]
    summary['regressing_mesh_cases']=[n for n in held if report[n]['corrected']['mesh_mean']>report[n]['baseline']['mesh_mean']]
    dump(OUT/'metrics.json',report);dump(OUT/'summary.json',summary);dump(OUT/'cases.json',cases)
    print(json.dumps(summary,indent=2));print('Neutral',json.dumps(report['neutral'],indent=2));print('Walk',json.dumps(report['walk'],indent=2))


if __name__=='__main__':run()
