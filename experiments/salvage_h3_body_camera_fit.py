"""One bounded body/camera alignment trial followed by arm refinement."""
import sys
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from experiments import salvage_h3_region_fit as prior
from experiments.salvage_h3_region_fit import old,BASE,H3,ARM,DT,components,chamfer,novel_project
from animagic.stages.ik import axis_angle_to_matrix
from review_h3_fall import foreground

OUT=ROOT/'experiments/out/salvage_h3_body_camera_fit'
BODY=[0,9,10,11,12,16,17,18]
ACTIVE=BODY+ARM

class RegionModel(prior.RegionModel):
    def __init__(self,rig,cam):
        super().__init__(rig,cam)
        full=np.linspace(0,len(rig.verts_arm)-1,500,dtype=int)
        self.full_slice=slice(len(self.ids),len(self.ids)+len(full))
        self.ids=np.r_[self.ids,full]
        coeff=rig.weights[:,:,None]*(rig.verts_arm[:,None,:]-rig.heads[None,:,:])
        self.region_coeff=torch.tensor(coeff[self.ids]);self.region_weights=torch.tensor(rig.weights[self.ids])
        self.regions=[*self.slices,self.head_slice,self.full_slice]

def targets(rgb,prefix):
    hands,masks=components(rgb,'hands');head,hm=components(rgb,'head');fm=foreground(rgb)
    y,x=np.where(fm);cloud=np.stack([x,y],1).astype(float)
    cloud=cloud[np.linspace(0,len(cloud)-1,500,dtype=int)]
    for name,mask in zip(['Rhand','Lhand','head','full'],[*masks,*hm,fm]):
        cv2.imwrite(str(OUT/f'{prefix}-{name}.png'),mask*255)
    return [torch.tensor(c,dtype=DT)for c in [hands[1],hands[0],head[0],cloud]]

def solve(m,local,root,source_targets,novel_targets,camera,weight,rows,envelope,tag,steps=320):
    local=torch.tensor(local);root=torch.tensor(root);en=torch.tensor(envelope)
    raw=torch.zeros((len(ACTIVE),3),dtype=DT,requires_grad=True)
    cr=torch.zeros(6,dtype=DT,requires_grad=True)
    bounds=torch.tensor([.45]*len(BODY)+[.6]*len(ARM),dtype=DT)[:,None]
    landing=53 if len(local)>1 else 0
    with torch.no_grad():_,P0,_,_=m.evaluate(local,root)
    if rows:
        fi=torch.tensor([r['frame']for r in rows]);ji=torch.tensor([m.point_names.index(r['point'])for r in rows])
        uv=torch.tensor([r['uv']for r in rows]);sigma=torch.tensor([r['sigma_px']for r in rows])
    def evaluate(arms):
        gate=torch.tensor([1.]*len(BODY)+[float(arms)]*len(ARM))[:,None]
        delta=bounds*torch.tanh(raw)*gate
        rot=axis_angle_to_matrix(en[:,None,None]*delta[None])
        changed=torch.stack([rot[:,ACTIVE.index(j)]@local[:,j]if j in ACTIVE else local[:,j]for j in range(22)],1)
        G,P,points,samples=m.evaluate(changed,root)
        cp=torch.tanh(cr)
        cam=dict(axes=camera['axes']@axis_angle_to_matrix(.35*cp[:3]).T,
                 scale=camera['scale']*torch.exp(.3*cp[3]),offset=camera['offset']+80*cp[4:])
        return changed,G,P,points,samples,m.surfaces(G,P),delta,cam
    history=[];optimizer=torch.optim.Adam([raw,cr],lr=.015);start=time.monotonic()
    for i in range(steps):
        arms=i>=steps//2
        optimizer.zero_grad();changed,G,P,points,samples,v,delta,cam=evaluate(arms)
        region_weights=[.5 if arms else 0.,.5 if arms else 0.,1.,.25]
        src=sum(w*chamfer(m.project(v[f,s]),t)for f,ts in source_targets.items()for s,t,w in zip(m.regions,ts,region_weights))/len(source_targets)
        nov=sum(w*chamfer(novel_project(v[landing,s],cam),t)for s,t,w in zip(m.regions,novel_targets,region_weights))
        loss=src+weight*nov+.3*delta.square().mean()+.05*torch.tanh(cr).square().mean()
        terms=dict(source_regions=src,novel_regions=nov)
        if rows:
            labels=(torch.sqrt(1+((m.project(points)[fi,ji]-uv)/sigma[:,None]).square())-1).mean()
            penetration=(torch.relu(float(m.rig.verts_arm[:,2].min())-samples[...,2])/.015).square().mean()
            smooth=(torch.diff(P-P0,n=2,dim=0)*24**2/10).square().mean()
            loss=loss+4*labels+10*penetration+.1*smooth
            terms.update(source_labels=labels,penetration=penetration,smooth=smooth)
        assert torch.isfinite(loss);loss.backward();optimizer.step()
        if i in [0,steps//2-1,steps-1]:
            record=dict(step=i,loss=float(loss.detach()),terms={k:float(v.detach())for k,v in terms.items()})
            history.append(record);print(tag,record,flush=True)
    with torch.no_grad():changed,G,P,points,samples,v,delta,cam=evaluate(True)
    result=dict(local=changed.numpy(),R=G.numpy(),position=P.numpy(),points=points.numpy(),fps=24,delta=delta.numpy(),envelope=envelope)
    np.savez_compressed(OUT/(tag+'.npz'),**result)
    old.save(OUT/(tag+'-camera.json'),{k:v.tolist()for k,v in cam.items()})
    old.save(OUT/(tag+'-optimization.json'),dict(history=history,seconds=time.monotonic()-start))
    return result,v.numpy()

def prepare():
    OUT.mkdir(exist_ok=False)
    paths=[Path(__file__),Path(prior.__file__),Path(old.__file__),BASE,old.RIG,old.GLB,old.CAMERA,old.SOURCE,
           old.OUT/'annotations.json',H3/'raw-123.png',H3/'generated.mp4',prior.OUT/'inferred-camera.json',
           ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz']
    old.save(OUT/'protocol.json',dict(hashes={str(p.relative_to(ROOT)):old.digest(p)for p in paths},
        hypothesis='Body/head alignment plus an adjustable novel camera can avoid arms compensating for a wrong frozen body pose. Compare matched source-only and source+H3 fits.',
        budget='One synthetic recovery control and two 320-step fits, first160 body/camera, final160 also arms. No sweep or new inference.',
        fixed='Original source camera, skin, rig, root translations, leg local rotations. Smooth correction envelope38..68 peak53. Body local rotvec components bounded .45rad; arms .6rad.',
        camera='Prior experiment weak-perspective camera initialization; fit rotation components within .35rad, logscale .3 and offset80px. Source camera anchors global orientation; this does not establish true H3 calibration.',
        evidence='Source head/full masks at45,53 and hands in arm stage; H3 final-frame same regions. All original fit landmarks; no heldout labels in objective. Color and dominant skin regions are approximate, with no visibility-aware rendering.',
        priors='Fixed source camera, baseline motion, generated-view weight.35, smoothness, floor at rest-mesh minimum, bounded pose and camera corrections. Body/head orientation underdetermined by silhouettes.',
        control='Known prone_reach projected regions with seeded body/arm perturbation and perturbed novel camera; source fixed. Validate simultaneous recovery before fitting generated evidence.',
        evaluation='Source fit and reused heldout labels, frame60 arms, floor penetration, edge stretch, independent mesh views. No promotion from novel-view agreement alone.',
        status='Experimental novel-motion reconstruction. No new SkinTokens/GPU run, skin repair, delivery export or engine qualification.'))

def run():
    assert not (OUT/'h3.npz').exists()
    for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert old.digest(ROOT/p)==h,p
    torch.set_num_threads(2);torch.manual_seed(19)
    rig,cam,_,_=old.read_inputs();m=RegionModel(rig,cam)
    camera={k:torch.tensor(v,dtype=DT)for k,v in json.loads((prior.OUT/'inferred-camera.json').read_text()).items()if k in ['axes','scale','offset']}
    old.save(OUT/'inferred-camera.json',{k:v.tolist()for k,v in camera.items()})
    known=np.load(ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz')
    idx=list(known['labels']).index('prone_reach');truth=known['local'][idx:idx+1];rt=np.array([rig.heads[0]])
    with torch.no_grad():G,P,_,_=m.evaluate(torch.tensor(truth),torch.tensor(rt));v=m.surfaces(G,P)[0]
    seed=truth.copy();seed[:,ACTIVE]=Rotation.from_rotvec(np.random.default_rng(19).normal(0,.08,(len(ACTIVE),3))).as_matrix()@seed[:,ACTIVE]
    wrong=dict(camera);wrong['axes']=camera['axes']@torch.tensor(Rotation.from_rotvec([.06,-.04,.05]).as_matrix()).T
    with torch.no_grad():sg,sp,_,_=m.evaluate(torch.tensor(seed),torch.tensor(rt));sv=m.surfaces(sg,sp)[0]
    result,recovered=solve(m,seed,rt,{0:[m.project(v[s]).detach()for s in m.regions]},[novel_project(v[s],camera).detach()for s in m.regions],wrong,.35,[],np.ones(1),'control')
    control=dict(initial_surface_mean=float(torch.linalg.norm(sv-v,dim=-1).mean()),final_surface_mean=float(np.linalg.norm(recovered[0]-v.numpy(),axis=-1).mean()),
                 initial_joint_mean=float(torch.linalg.norm(sp-P,dim=-1).mean()),final_joint_mean=float(np.linalg.norm(result['position']-P.numpy(),axis=-1).mean()))
    old.save(OUT/'controls.json',control);print(control,flush=True)
    assert control['final_surface_mean']<control['initial_surface_mean']*.5,'Joint recovery failed; stop before real fit'
    cap=cv2.VideoCapture(str(old.SOURCE));source={}
    for f in [45,53]:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,bgr=cap.read();assert ok;source[f]=targets(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),f'source-{f}')
    cap.release()
    novel=targets(cv2.cvtColor(cv2.imread(str(H3/'raw-123.png')),cv2.COLOR_BGR2RGB),'h3')
    z=np.load(BASE);t=np.arange(120);u=np.clip(np.minimum((t-38)/15,(68-t)/15),0,1);en=u**3*(10-15*u+6*u*u)
    rows=[r for r in json.loads((old.OUT/'annotations.json').read_text())['labels']if r['split']=='fit']
    for tag,weight in [('source_only',0.),('h3',.35)]:solve(m,z['local'],z['position'][:,0],source,novel,camera,weight,rows,en,tag)

if __name__=='__main__':prepare()if sys.argv[1]=='prepare'else run()
