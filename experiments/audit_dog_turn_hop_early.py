"""Independent motion/shape decisions for the frozen early challenge-pose trial."""
from pathlib import Path
import json, hashlib
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/dog_actionmesh_turn_hop'
FIT=OUT/'skeletal/early-fit'

def rigid_rotation(rest, posed):
    x=rest-rest.mean(0);y=posed-posed.mean(0)
    u,_,vt=np.linalg.svd(x.T@y);r=vt.T@u.T
    if np.linalg.det(r)<0:vt[-1]*=-1;r=vt.T@u.T
    return r

def main():
    r=np.load(OUT/'skeletal/rig_data.npz');d=np.load(FIT/'evaluated.npz')
    rest=r['verts_world'];target=d['target'];candidate=d['vertices'];faces=r['faces']
    edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    lengths=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
    valid=lengths>1e-7;edges=edges[valid];lengths=lengths[valid]
    strain={n:abs(np.log(np.maximum(np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/lengths,1e-8))) for n,v in [('dense',target),('skeletal',candidate)]}
    regions={};gates={};height=np.ptp(rest[:,2])
    for side,sgn in [('left',1),('right',-1)]:
        for limb,ysign in [('front',-1),('hind',1)]:
            quadrant=(rest[:,0]*sgn>.025)&(rest[:,1]*ysign>.06)
            core=quadrant&(rest[:,2]<.035)
            assert core.sum()>10
            angles=[]
            for a,b in zip(target,candidate):
                R0=rigid_rotation(rest[core],a[core]);R1=rigid_rotation(rest[core],b[core])
                angles.append(float(np.degrees(Rotation.from_matrix(R1@R0.T).magnitude())))
            info=dict(paw_orientation_error_degrees=angles,orientation_p95_degrees=float(np.percentile(angles,95)),
                center_error_over_height=np.linalg.norm(target[:,core].mean(1)-candidate[:,core].mean(1),axis=1).tolist(),shape={})
            info['center_error_over_height']=(np.array(info['center_error_over_height'])/height).tolist()
            for region,mask in [('paw_and_wrist',quadrant&(rest[:,2]<.10)),('distal_core',core),('connecting_collar',quadrant&(rest[:,2]>=.035)&(rest[:,2]<.10))]:
                use=mask[edges].all(1);assert use.sum()>0
                vals={n:float(np.percentile(s[:,use],95)) for n,s in strain.items()}
                bound=vals['dense']*1.25+.02;passed=vals['skeletal']<=bound
                info['shape'][region]=dict(**vals,bound=bound,passed=bool(passed))
                gates[f'{limb}_{side}/{region}']=bool(passed)
            regions[f'{limb}_{side}']=info
    fit=json.loads((FIT/'metrics.json').read_text())
    report=dict(frame_indices=d['frame_indices'].tolist(),scope='Only preregistered challenge poses; no full-clip or contact acceptance',
        technical_motion=fit['gates'],deformation_gates=gates,regions=regions,
        early_decision='proceed_to_full_fit' if all(fit['gates'].values()) and all(gates.values()) else 'stop_and_diagnose',
        limitations=['Paw patch rotations are geometric descriptors, not measured anatomical joint angles.','Independent articulation probes and visual review remain separate.'],
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [FIT/'motion.npz',FIT/'evaluated.npz',OUT/'rig-feasibility-protocol.json']})
    (FIT/'early-decision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['technical_motion','deformation_gates','early_decision']},indent=2))

if __name__=='__main__':main()
