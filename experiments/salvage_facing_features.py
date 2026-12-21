"""Bounded head-facing evidence test; original body/arms/skin stay fixed."""
from pathlib import Path
import sys,json
import numpy as np
import torch
import cv2
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from experiments import salvage_h3_region_fit as previous
from experiments.salvage_h3_region_fit import old,BASE,DT,components,chamfer
from animagic.stages.ik import axis_angle_to_matrix
OUT=ROOT/'experiments/out/salvage_facing_features'
ACTIVE=[17]
# Agent-reviewed visible profile tips. These are approximate surface observations,
# not exact joints or an automatic detector. Ears/far shoulders remain unknown.
OBS={45:dict(nose=[351,304],brim=[366,254]),49:dict(nose=[341,456],brim=[332,396]),
     53:dict(nose=[367,513],brim=[335,452]),57:dict(nose=[389,500],brim=[356,449]),
     64:dict(nose=[418,385],brim=[424,326])}
KNOTS=[38,45,49,53,57,64,68]

class Model(previous.RegionModel):
    def __init__(self,rig,cam):
        super().__init__(rig,cam)
        v=rig.verts_arm;dom=rig.weights.argmax(1)
        # Front center of the cap brim: selected geometrically then visually reviewed.
        candidates=np.flatnonzero((dom==17)&(v[:,2]>.79)&(v[:,2]<.81))
        brim=int(candidates[v[candidates,1].argmin()])
        head=np.flatnonzero(dom==17);nose=int(head[v[head,1].argmin()])
        groups=[np.array([nose]),np.array([brim])]
        coeff=rig.weights[:,:,None]*(v[:,None,:]-rig.heads[None,:,:])
        self.feature_coeff=torch.tensor(np.stack([coeff[x].mean(0)for x in groups]))
        self.feature_weights=torch.tensor(np.stack([rig.weights[x].mean(0)for x in groups]))
        self.feature_ids=[x.tolist()for x in groups]
    def features(self,G,P):return self.skin(G,P,self.feature_coeff,self.feature_weights)

def basis():
    B=np.zeros((120,len(KNOTS)-2))
    for f in range(39,68):
        k=np.searchsorted(KNOTS,f,side='right')-1
        u=(f-KNOTS[k])/(KNOTS[k+1]-KNOTS[k]);u=u*u*(3-2*u)
        if k>0:B[f,k-1]+=1-u
        if k+1<len(KNOTS)-1:B[f,k]+=u
    return B

def solve(m,local,root,clouds,obs,B,weight,tag,initial_delta=None):
    local=torch.tensor(local);root=torch.tensor(root);B=torch.tensor(B)
    init=np.zeros((B.shape[1],3)) if initial_delta is None else np.arctanh(np.clip(np.linalg.lstsq(B.numpy(),initial_delta,rcond=None)[0]/1.6,-.999999,.999999))
    raw=torch.tensor(init,dtype=DT,requires_grad=True)
    frames=sorted(clouds)
    def evaluate():
        delta=B@(1.6*torch.tanh(raw))
        rot=axis_angle_to_matrix(delta)
        changed=torch.stack([rot@local[:,j]if j==17 else local[:,j]for j in range(22)],1)
        G,P,points,samples=m.evaluate(changed,root)
        return changed,G,P,points,m.surfaces(G,P),m.features(G,P),delta
    history=[];opt=torch.optim.Adam([raw],lr=.025)
    for i in range(300):
        opt.zero_grad();changed,G,P,points,v,features,delta=evaluate()
        region=sum(chamfer(m.project(v[f,m.head_slice]),clouds[f])for f in frames)/len(frames)
        point=sum((((m.project(features[f])-obs[f])/12)**2).mean()for f in frames)/len(frames)
        smooth=(torch.diff(delta,n=2,dim=0)*24**2/100).square().mean()if len(local)>2 else torch.tensor(0.)
        loss=region+weight*point+.01*delta.square().mean()+.2*smooth
        assert torch.isfinite(loss);loss.backward();opt.step()
        if i in [0,149,299]:
            r=dict(step=i,loss=float(loss.detach()),region=float(region.detach()),features=float(point.detach()))
            history.append(r);print(tag,r,flush=True)
    with torch.no_grad():changed,G,P,points,v,features,delta=evaluate()
    envelope=(B.abs().sum(1)>0).numpy().astype(float)
    z=dict(local=changed.numpy(),R=G.numpy(),position=P.numpy(),points=points.numpy(),fps=24,envelope=envelope,delta=delta.numpy())
    np.savez_compressed(OUT/(tag+'.npz'),**z)
    old.save(OUT/(tag+'-optimization.json'),history)
    return z,v.numpy(),features.numpy()

def visibility(m,verts,points):
    # Perspective-correct ray/triangle depth check in the fixed source camera.
    vcam=verts@m.camR.numpy().T+m.camt.numpy();depth=-vcam[:,2]
    uv=m.project(torch.tensor(verts)).numpy();q=m.project(torch.tensor(points)).numpy()
    triangles=uv[m.rig.faces];a,b,c=triangles[:,0],triangles[:,1],triangles[:,2]
    den=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1])
    valid=abs(den)>1e-10;safe=np.where(valid,den,1);results=[]
    for pt,p3 in zip(q,points):
        u=((b[:,1]-c[:,1])*(pt[0]-c[:,0])+(c[:,0]-b[:,0])*(pt[1]-c[:,1]))/safe
        v=((c[:,1]-a[:,1])*(pt[0]-c[:,0])+(a[:,0]-c[:,0])*(pt[1]-c[:,1]))/safe
        w=1-u-v;inside=valid&(u>=-1e-6)&(v>=-1e-6)&(w>=-1e-6)
        z=1/(np.stack([u,v,w],1)/depth[m.rig.faces]).sum(1)
        nearest=float(z[inside].min())if inside.any()else None
        pd=float(-(p3@m.camR.numpy().T+m.camt.numpy())[2])
        results.append(dict(uv=pt.tolist(),depth=pd,front_depth=nearest,visible=nearest is not None and pd-nearest<.006))
    return results

def prepare():
    assert not (OUT/'protocol.json').exists()
    rig,cam,_,_=old.read_inputs();m=Model(rig,cam)
    old.save(OUT/'features.json',dict(names=['nose','brim'],vertex_groups=m.feature_ids,observations=OBS,sigma_px=12,
        reviewer='Codex image inspection 2026-09-12',unknown='Ears, hidden eyes and precise shoulder surface correspondence. No invented targets.',
        correspondence='Approximate visible tip to fixed mesh surface proxy; AI shape drift and profile-tip material identity remain uncertain.'))
    paths=[Path(__file__),Path(previous.__file__),Path(old.__file__),BASE,old.RIG,old.GLB,old.CAMERA,old.SOURCE,OUT/'features.json',old.OUT/'annotations.json',ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz']
    old.save(OUT/'protocol.json',dict(hashes={str(p.relative_to(ROOT)):old.digest(p)for p in paths},
        path='Experimental video reconstruction, one-shot Salvage fall; head-facing diagnostic',
        hypothesis='Identified nose and cap-brim features recover head facing better than a head region alone, without letting body or arms compensate.',
        budget='One 300-step outline fit followed by 300-step feature refinement, for known control and real sequence. Staged amendment after cold feature initialization failed known-pose recovery; retained in ../salvage_facing_features_brow_proxy/cold-feature-control. No sweep.',
        motion='Only Head local rotation changes. Root, neck, torso, arms, legs and all skin weights fixed. Smoothstep interpolated rotvec knots38,45,49,53,57,64,68; endpoints zero; components bounded1.6rad.',
        evidence='Source head regions and manually checked visible nose/brim at45,49,53,57,64. Source camera fixed assumption. Reused heldout frames8,38,60,105 excluded from fit. No new H3 observations.',
        priors='Baseline motion, camera, bounded head corrections and temporal regularization. Source feature identity approximate; ears/shoulders not reliable enough to add.',
        control='Known neutral head rotated to create a wrong initialization; exact source projected regions versus identified features. Check synthetic visibility and pose recovery, then render truth/wrong/recovered.',
        evaluation='Original labels, heldout head error at60, sampled source/alternate mesh views, head orientation and neck deformation. Hands/body must remain numerically unchanged. No promotion without whole-action quality.',
        services='Existing SkinTokens GLB and curve fit reused. Local CPU and Blender diagnostics, no new fal/GPU inference or skin repair. Manual evidence feasibility test, not an automated detector.'))

def run():
    for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert old.digest(ROOT/p)==h,p
    assert not (OUT/'features.npz').exists();torch.set_num_threads(2)
    rig,cam,_,_=old.read_inputs();m=Model(rig,cam)
    known=np.load(ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz');k=list(known['labels']).index('neutral')
    truth=known['local'][k:k+1];root=np.array([rig.heads[0]])
    with torch.no_grad():G,P,points,_=m.evaluate(torch.tensor(truth),torch.tensor(root));v=m.surfaces(G,P);feat=m.features(G,P)
    coeff=rig.weights[:,:,None]*(rig.verts_arm[:,None,:]-rig.heads[None,:,:])
    full=np.einsum('tjab,njb->tna',G.numpy(),coeff)+np.einsum('nj,tja->tna',rig.weights,P.numpy())
    visible=visibility(m,full[0],feat.numpy()[0]);old.save(OUT/'control-visibility.json',visible)
    assert all(x['visible']for x in visible),'Selected synthetic features are occluded; stop before fit'
    np.savez_compressed(OUT/'control_truth.npz',local=truth,R=G.numpy(),position=P.numpy(),points=points.numpy(),fps=24,envelope=np.ones(1))
    wrong=truth.copy();wrong[:,17]=Rotation.from_rotvec([.15,.45,-.6]).as_matrix()@wrong[:,17]
    with torch.no_grad():wg,wp,wpt,_=m.evaluate(torch.tensor(wrong),torch.tensor(root))
    np.savez_compressed(OUT/'control_wrong.npz',local=wrong,R=wg.numpy(),position=wp.numpy(),points=wpt.numpy(),fps=24,envelope=np.ones(1))
    controls={}
    for tag,weight in [('control_region',0),('control_features',3)]:
        z,_,f=solve(m,wrong,root,{0:m.project(v[0,m.head_slice]).detach()},{0:m.project(feat[0]).detach()},np.ones((1,1)),weight,tag,initial_delta=region_delta if weight else None)
        region_delta=z['delta']
        controls[tag]=dict(head_rotation_error_deg=float(Rotation.from_matrix(z['R'][0,17]@G.numpy()[0,17].T).magnitude()*180/np.pi),feature_3d_error=float(np.linalg.norm(f[0]-feat.numpy()[0],axis=-1).mean()))
    old.save(OUT/'controls.json',controls);print(controls,flush=True)
    assert controls['control_features']['head_rotation_error_deg']<5,'Facing recovery control failed'
    clouds={};obs={}
    for f,data in OBS.items():
        rgb=cv2.cvtColor(cv2.imread(str(OUT/f'source-{f:03d}.png')),cv2.COLOR_BGR2RGB)
        cloud,mask=components(rgb,'head');clouds[f]=torch.tensor(cloud[0]);obs[f]=torch.tensor([data['nose'],data['brim']],dtype=DT)
        cv2.imwrite(str(OUT/f'head-mask-{f}.png'),mask[0]*255)
    z=np.load(BASE)
    initial=None
    for tag,weight in [('region_only',0),('features',3)]:
        result,_,_=solve(m,z['local'],z['position'][:,0],clouds,obs,basis(),weight,tag,initial_delta=initial)
        initial=result['delta']

if __name__=='__main__':prepare()if sys.argv[1]=='prepare'else run()
