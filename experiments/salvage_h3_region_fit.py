"""Bounded source-only versus H3 hand-region arm correction on the saved fall."""
from pathlib import Path
import json
import sys
import time
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import salvage_landmark_fall as old
from animagic.stages.ik import axis_angle_to_matrix

OUT=ROOT/'experiments/out/salvage_h3_region_fit'
BASE=ROOT/'experiments/out/salvage_curve_fall/candidate.npz'
H3=ROOT/'experiments/out/h3_landing_margin'
ARM=[13,14,15,19,20,21]
DT=torch.float64


def components(rgb,kind):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    lo,hi=(106,132) if kind=='hands' else (80,105)
    mask=((hsv[:,:,0]>=lo)&(hsv[:,:,0]<=hi)&(hsv[:,:,1]>=75)&(hsv[:,:,2]>=60)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    ids=sorted(range(1,n),key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True)[:2 if kind=='hands' else 1]
    assert all(stats[i,cv2.CC_STAT_AREA]>100 for i in ids)
    ids=sorted(ids,key=lambda i:centers[i,0])
    clouds=[]
    for i in ids:
        y,x=np.where(labels==i);xy=np.stack([x,y],1).astype(float)
        clouds.append(xy[np.linspace(0,len(xy)-1,min(160,len(xy)),dtype=int)])
    return clouds,[(labels==i).astype(np.uint8) for i in ids]


class RegionModel(old.Model):
    def __init__(self,rig,cam):
        super().__init__(rig,cam)
        dom=rig.weights.argmax(1)
        self.hand_ids=[np.flatnonzero(dom==j)[::6] for j in [15,21]]
        self.head_ids=np.flatnonzero(dom==17)[::16]
        ids=np.r_[*self.hand_ids,self.head_ids]
        self.ids=ids
        coeff=rig.weights[:,:,None]*(rig.verts_arm[:,None,:]-rig.heads[None,:,:])
        self.region_coeff=torch.tensor(coeff[ids]);self.region_weights=torch.tensor(rig.weights[ids])
        a=len(self.hand_ids[0]);b=a+len(self.hand_ids[1])
        self.slices=[slice(0,a),slice(a,b)];self.head_slice=slice(b,len(ids))

    def surfaces(self,G,P):return self.skin(G,P,self.region_coeff,self.region_weights)


def chamfer(pred,target):
    d=torch.cdist(pred,target).square()
    return (d.min(-1).values.mean()+d.min(-2).values.mean())/(2*20**2)


def novel_project(points,camera):
    return camera['scale']*(points@camera['axes'].T)+camera['offset']


def solve(m,local,root,targets,novel_camera,novel_targets,weight,rows,envelope,tag):
    local=torch.tensor(local);root=torch.tensor(root)
    raw=torch.zeros((6,3),dtype=DT,requires_grad=True)
    en=torch.tensor(envelope,dtype=DT)
    eye=torch.eye(3,dtype=DT)
    def evaluate():
        delta=.6*torch.tanh(raw)
        rotations=axis_angle_to_matrix(en[:,None,None]*delta[None])
        changed=torch.stack([rotations[:,ARM.index(j)]@local[:,j] if j in ARM else local[:,j] for j in range(22)],1)
        G,P,points,samples=m.evaluate(changed,root)
        return changed,G,P,points,samples,m.surfaces(G,P),delta
    with torch.no_grad():_,P0,_,_=m.evaluate(local,root)
    if rows:
        fi=torch.tensor([r['frame'] for r in rows]);ji=torch.tensor([m.point_names.index(r['point']) for r in rows])
        uv=torch.tensor([r['uv'] for r in rows],dtype=DT);sigma=torch.tensor([r['sigma_px'] for r in rows],dtype=DT)
    landing=53 if len(local)>1 else 0
    def losses():
        changed,G,P,points,samples,vertices,delta=evaluate()
        source=m.project(vertices[landing]);new=novel_project(vertices[landing],novel_camera)
        terms={'source_regions':sum(chamfer(source[s],t) for s,t in zip(m.slices,targets))/2,
               'novel_regions':sum(chamfer(new[s],t) for s,t in zip(m.slices,novel_targets))/2,
               'prior':delta.square().mean()}
        loss=terms['source_regions']+weight*terms['novel_regions']+.3*terms['prior']
        if rows:
            terms['source_labels']=(torch.sqrt(1+((m.project(points)[fi,ji]-uv)/sigma[:,None]).square())-1).mean()
            ids=np.r_[m.contact_ids['L_palm'],m.contact_ids['R_palm']]
            floor=float(m.rig.verts_arm[:,2].min())
            terms['penetration']=(torch.relu(floor-samples[:,ids,2])/.015).square().mean()
            correction=P-P0
            terms['smooth']=(torch.diff(correction,n=2,dim=0)*24**2/10).square().mean()
            loss=loss+2*terms['source_labels']+.5*terms['penetration']+.1*terms['smooth']
        return loss,terms
    optimizer=torch.optim.Adam([raw],lr=.02);start=time.monotonic();history=[]
    for i in range(240):
        optimizer.zero_grad();loss,terms=losses();assert torch.isfinite(loss);loss.backward();optimizer.step()
        if i in [0,119,239]:
            history.append(dict(step=i,loss=float(loss.detach()),terms={k:float(v.detach()) for k,v in terms.items()}))
            print(tag,i,round(float(loss.detach()),4),flush=True)
    with torch.no_grad():changed,G,P,points,samples,vertices,delta=evaluate()
    result=dict(local=changed.numpy(),R=G.numpy(),position=P.numpy(),points=points.numpy(),fps=24,delta=delta.numpy(),envelope=envelope)
    np.savez_compressed(OUT/(tag+'.npz'),**result)
    old.save(OUT/(tag+'-optimization.json'),dict(history=history,seconds=time.monotonic()-start,steps=240))
    return result,vertices.numpy()


def prepare():
    OUT.mkdir(exist_ok=False)
    paths=[Path(__file__),Path(old.__file__),BASE,old.RIG,old.GLB,old.CAMERA,old.SOURCE,
           old.OUT/'annotations.json',H3/'generated.mp4',H3/'raw-123.png',H3/'coordinate_map.json']
    old.save(OUT/'protocol.json',dict(path='Novel-motion video reconstruction, diagnostic H3 hand-region fit',
        hashes={str(p.relative_to(ROOT)):old.digest(p) for p in paths},
        hypothesis='Separate hand-region surface projections from an inferred additional view improve landing arms beyond a source-only correction.',
        budget='Two synthetic calibrated-camera controls and two local fall corrections,240 Adam steps each. No new fal or GPU inference, no parameter sweep.',
        fixed='Rig, skin, source, non-arm local rotations, root path and baseline sequence. Six upperarm/forearm/hand local rotations get one constant bounded correction with a smooth38..68 frame envelope, maximal at53.',
        camera='Nominal world-up -45degree orientation from original camera; weak-perspective scale/offset fitted to frozen baseline head and generated cyan head extent. An inferred normalization, not calibrated extrinsics. Freeze before comparing fits.',
        input_semantics='Two blue hand regions, not rejected flow points or exact wrist targets. Source-side L/R assignment inherited from checked noncrossing image order.',
        control='Exact projected hand-vertex clouds from known prone_reach pose, perturbed arm initialization, known camera. Tests numerical benefit when geometry/camera are correct; not H3 geometry accuracy.',
        evaluation='Compare baseline,source-only,H3 on original fit/held-out landmarks, each arm, full-mesh floor penetration, motion smoothness, independent rendered views and mesh deformation. Report H3 objective separately from source fidelity.',
        acceptance='No promotion from better H3 agreement alone; preserve regressions and missing far shoulder/hidden-leg truth.',
        services='Local CPU fitting and Blender diagnostic renders only; existing SkinTokens rig and GPU motion reused. No animation delivery or engine qualification.'))
    (OUT/'workflow-review.md').write_text('Initial status: needs_review. Source-only ablation and H3 soft hand-region fit on saved fall. See protocol.json.\n')


def run():
    assert not (OUT/'h3.npz').exists()
    for path,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert old.digest(ROOT/path)==h,path
    torch.set_num_threads(2);torch.manual_seed(19)
    rig,cam,_,_=old.read_inputs();m=RegionModel(rig,cam)
    z=np.load(BASE);local=z['local'];root=z['position'][:,0]
    turn=Rotation.from_euler('z',-45,degrees=True).as_matrix()
    axes=torch.tensor((cam.R_wc@turn.T)[[0,1]]*np.array([[1],[-1]]),dtype=DT)
    rgb=cv2.cvtColor(cv2.imread(str(H3/'raw-123.png')),cv2.COLOR_BGR2RGB)
    clouds,masks=components(rgb,'hands');head_cloud,head_masks=components(rgb,'head')
    # x-order is R then L in these checked frames; novel source keeps that order.
    new_targets=[torch.tensor(clouds[1]),torch.tensor(clouds[0])]
    for label,mask in zip(['R','L'],masks):cv2.imwrite(str(OUT/f'h3-{label}-mask.png'),mask*255)
    cv2.imwrite(str(OUT/'h3-head-mask.png'),head_masks[0]*255)
    with torch.no_grad():G,P,_,_=m.evaluate(torch.tensor(local),torch.tensor(root));verts=m.surfaces(G,P)[53];head=verts[m.head_slice]@axes.T
    target=torch.tensor(head_cloud[0]);a=head.max(0).values-head.min(0).values;b=target.max(0).values-target.min(0).values
    scale=(a*b).sum()/a.square().sum();offset=(target.max(0).values+target.min(0).values)/2-scale*(head.max(0).values+head.min(0).values)/2
    camera=dict(axes=axes,scale=scale,offset=offset)
    old.save(OUT/'inferred-camera.json',dict(axes=axes.tolist(),scale=float(scale),offset=offset.tolist(),head_projected_extent=a.tolist(),target_head_extent=b.tolist(),
        limits='Head extent alone cannot recover a camera. Nominal orientation and frozen incorrect baseline head are assumptions; no independent torso calibration.'))
    source=cv2.cvtColor(cv2.imread(str(ROOT/'experiments/out/h3_fall_keyframes/landing/input.png')),cv2.COLOR_BGR2RGB)
    clouds,_=components(source,'hands');targets=[torch.tensor(clouds[1]),torch.tensor(clouds[0])]
    # Calibrated synthetic control uses exact same hand surface sampling.
    known=np.load(ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz')
    idx=list(known['labels']).index('prone_reach');truth=known['local'][idx:idx+1];rt=np.array([rig.heads[0]])
    with torch.no_grad():kg,kp,_,_=m.evaluate(torch.tensor(truth),torch.tensor(rt));kv=m.surfaces(kg,kp)[0];sp=m.project(kv);np_=novel_project(kv,camera)
    prior=truth.copy();perturb=Rotation.from_rotvec(np.random.default_rng(19).normal(0,.12,(6,3))).as_matrix()
    prior[:,ARM]=perturb@prior[:,ARM]
    control={}
    for tag,weight in [('control_source',0.),('control_h3',.35)]:
        result,v=solve(m,prior,rt,[sp[s].detach() for s in m.slices],camera,[np_[s].detach() for s in m.slices],weight,[],np.ones(1),tag)
        control[tag]=dict(arm_joint_mean=float(np.linalg.norm(result['position'][0,ARM]-kp.numpy()[0,ARM],axis=-1).mean()),
                         hand_surface_mean=float(np.linalg.norm(v[0,:m.head_slice.start]-kv.numpy()[:m.head_slice.start],axis=-1).mean()))
    old.save(OUT/'controls.json',control)
    assert control['control_h3']['hand_surface_mean']<=control['control_source']['hand_surface_mean'],'Known-camera hand recovery did not improve; diagnose before actual fit'
    times=np.arange(120);u=np.clip(np.minimum((times-38)/15,(68-times)/15),0,1);envelope=u**3*(10-15*u+6*u*u)
    rows=[r for r in json.loads((old.OUT/'annotations.json').read_text())['labels'] if r['split']=='fit' and r['point'] in [rig.bone_names[j] for j in ARM]+['L_palm','R_palm']]
    for tag,weight in [('source_only',0.),('h3',.35)]:solve(m,local,root,targets,camera,new_targets,weight,rows,envelope,tag)
    print('Completed bounded control and fall comparisons',flush=True)


if __name__=='__main__':
    prepare() if sys.argv[1]=='prepare' else run()
