"""Frozen root/pose recovery control and actual-fall profile preparation."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.contact_recovery import RecoveryProfile,Model,solve
from animagic.measurements import digest
OUT=ROOT/'experiments/out/salvage_contact_recovery'
RIG=ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz'
CAM=RIG.parent/'turnaround/cameras.json'
OLD=ROOT/'experiments/out/salvage_landmark_fall'


def pin(p):return dict(path=str(p),sha256=digest(p))
def save(p,data):p.write_text(json.dumps(data,indent=2)+'\n')


def prepare():
    OUT.mkdir(exist_ok=False)
    r=load_rig(RIG);dom=r.weights.argmax(1)
    reg=json.loads((OLD/'surface_regions.json').read_text())
    reg.update({n:np.flatnonzero(np.isin(dom,bs)).tolist() for n,bs in [('L_foot',[3,4]),('R_foot',[7,8])]})
    reg['belly']=json.loads((ROOT/'experiments/out/salvage_curve_fall/body_support.json').read_text())['belly_vertex_ids']
    labels=json.loads((OLD/'annotations.json').read_text())['labels']
    contacts=json.loads((OLD/'contacts.json').read_text())['intervals']
    names=['Hip','Waist','L_Clavicle','R_Clavicle','L_Upperarm','R_Upperarm','L_Forearm','R_Forearm','L_Hand','R_Hand','Head','L_Thigh','R_Thigh','L_Calf','R_Calf','L_Foot','R_Foot']
    # Rig names are explicit and pinned, not an inferred global anatomy policy.
    print(r.bone_names,flush=True)
    limits=dict(zip(names,[20,15,10,10,55,55,50,50,60,60,25,20,20,30,30,35,35]))
    assert set(limits)<=set(r.bone_names)
    p=dict(version=1,rig_sha256=digest(RIG),source=pin(ROOT/'experiments/out/salvage_goofy_fall/reference.mp4'),
           camera=pin(CAM),camera_view='side_high',fps=24,frames=120,settled_from=90,regions=reg,
           observations=[{k:o[k] for k in ['frame','point','uv','sigma_px','split']} for o in labels],
           supports=[dict(**c,tolerance=.01,stationary=False) for c in contacts]+[dict(region='belly',start=56,end=119,tolerance=.01,stationary=False)],
           floor_z=float(r.verts_world[:,2].min()),joint_limits_deg=limits,
           knot_spacing_seconds=.25,adam_steps=300,lbfgs_steps=80,
           assumptions=['Original camera and sparse manually checked anatomical/surface correspondences; no automatic detector.',
             'Root translation and bounded local rotation corrections share a smooth trajectory. Unlisted local joints remain inferred.',
             'Ground/support intervals and settled-from90 are prior source review, not learned classifications.',
             'Same original SkinTokens rig; no collision repair or weight changes. Full mesh floor loss and independent exported collision rejection.',
             'Held-out frames8,38,60,105 have been seen in prior development; not new generalization evidence.'])
    RecoveryProfile.model_validate(p);save(OUT/'fall-profile.json',p)
    save(OUT/'protocol.json',dict(hypothesis='Recover missing world trajectory and support with bounded corrections, preserving root-relative pose instead of refitting independent absolute rotations.',
        budget='One known grounded 3D articulation preservation/recovery control; one actual-fall solve,300Adam+80LBFGS each. No GPU rerun or sweep.',
        acceptance='Known root/joint recovery improves, held-out image error improves and correct start preserved. Actual fall must improve landing and source agreement; shared gates remain authoritative.',
        fixed=dict(rig=pin(RIG),source=p['source'],camera=p['camera'],annotations=pin(OLD/'annotations.json'),profile=pin(OUT/'fall-profile.json')),
        limitations=p['assumptions']))


def controls():
    assert not (OUT/'known-metrics.json').exists()
    r=load_rig(RIG);p=RecoveryProfile.model_validate_json((OUT/'fall-profile.json').read_text())
    truth=np.load(ROOT/'experiments/out/salvage_curve_fall/known_truth.npz')
    local=truth['local'].copy();root=truth['root'].copy()
    m=Model(r,p)
    with torch.no_grad():G,P,pts,V=m.evaluate(torch.tensor(local),torch.tensor(root))
    root[:,2]+=p.floor_z-V.numpy()[...,2].min(1)
    with torch.no_grad():G,P,pts,V=m.evaluate(torch.tensor(local),torch.tensor(root))
    uv=m.project(pts).numpy();exact=[dict(o.model_dump(),uv=uv[o.frame,m.point_names.index(o.point)].tolist()) for o in p.observations]
    # Independent known geometry supplies the actual lowest vertex per frame.
    # Each single-frame support asserts height only, not an invented planted patch.
    reg=dict(p.regions);support=[]
    for frame,idx in enumerate(V.numpy()[...,2].argmin(1)):
        name=f'known_support_{frame}';reg[name]=[int(idx)]
        support.append(dict(region=name,start=frame,end=frame,tolerance=.01,stationary=False))
    p=RecoveryProfile.model_validate(p.model_dump()|dict(regions=reg,supports=support,observations=exact,settled_from=None))
    np.savez_compressed(OUT/'known-truth.npz',local=local,R=G.numpy(),position=P.numpy(),root=root,fps=24)
    # Correct-start objective should be zero; run the same optimizer and retain
    # its best objective, so smoothing cannot move an already-correct trajectory.
    save(OUT/'known-profile.json',p.model_dump(mode='json'))
    result=solve(r,p,local,root,OUT/'known-preserve')
    a=np.load(result['motion']);assert abs(a['position']-P.numpy()).max()<1e-7
    prior=local.copy();prior[:,0]=Rotation.from_euler('y',4,degrees=True).as_matrix()@prior[:,0]
    prior_root=root+np.array([.02,-.035,.09])
    with torch.no_grad():_,pp,_,_=m.evaluate(torch.tensor(prior),torch.tensor(prior_root))
    result=solve(r,p,prior,prior_root,OUT/'known-recover')
    a=np.load(result['motion']);error=np.linalg.norm(a['position']-P.numpy(),axis=-1);before=np.linalg.norm(pp.numpy()-P.numpy(),axis=-1)
    rows=json.loads(Path(result['motion']).with_name('observation-errors.json').read_text());held=[o['error_px'] for o in rows if o['split']=='heldout']
    report=dict(correct_start_max_error=float(abs(np.load(OUT/'known-preserve/motion.npz')['position']-P.numpy()).max()),
                joint_mean_before=float(before.mean()),joint_mean_after=float(error.mean()),joint_max_after=float(error.max()),
                root_mean_after=float(error[:,0].mean()),heldout_mean_px=float(np.mean(held)),
                scope='Grounded known 3D articulation, exact sparse geometric projections and known support heights. Tests4degree root orientation plus translation error; not noisy hidden-joint recovery or a physically validated fall.')
    report['passed']=bool(report['correct_start_max_error']<1e-7 and error.mean()<before.mean()*.3 and report['root_mean_after']<.01 and report['heldout_mean_px']<5)
    save(OUT/'known-metrics.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
