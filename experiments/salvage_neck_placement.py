"""Fit neck swing to head placement with exact saved global head orientation."""
from pathlib import Path
import sys,json,time
import numpy as np
import cv2,torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from experiments import salvage_head_structure as prior
from experiments import salvage_facing_features as face
from experiments.salvage_h3_region_fit import old,DT,components
from animagic.stages.ik import axis_angle_to_matrix
OUT=ROOT/'experiments/out/salvage_neck_placement'
BASE=prior.OUT/'structure.npz'
FRAMES=prior.FRAMES

def bounds(uv):
    lo=uv.min(-2).values;hi=uv.max(-2).values
    return torch.cat([(lo+hi)/2,hi-lo],-1)

def solve(m,z,targets,B,tag,steps=300):
    local=torch.tensor(z['local']);root=torch.tensor(z['position'][:,0]);G0=torch.tensor(z['R']);P0=torch.tensor(z['position'])
    B=torch.tensor(B);raw=torch.zeros((B.shape[1],3),dtype=DT,requires_grad=True)
    fi=torch.tensor(sorted(targets));target=torch.tensor(np.array([targets[f]for f in sorted(targets)]),dtype=DT)
    rig=m.rig;ids=np.flatnonzero(rig.weights.argmax(1)==17);weights=torch.tensor(rig.weights[ids]);coeff=weights[:,:,None]*(torch.tensor(rig.verts_arm[ids])[:,None,:]-m.heads[None])
    basev=m.skin(G0[fi],P0[fi],coeff,weights)
    def evaluate():
        knot=1.2*raw/torch.sqrt(1+raw.square().sum(-1,keepdim=True))
        delta=B@knot;rot=axis_angle_to_matrix(delta)
        necklocal=rot@local[:,16];neckglobal=G0[:,11]@necklocal
        headlocal=neckglobal.transpose(-1,-2)@G0[:,17]
        changed=torch.stack([necklocal if j==16 else headlocal if j==17 else local[:,j]for j in range(22)],1)
        G,P=m.fk(changed,root)
        v=basev+torch.einsum('tab,nb->tna',G[fi,16]-G0[fi,16],coeff[:,16])+weights[:,17][None,:,None]*(P[fi,17]-P0[fi,17])[:,None]
        return changed,G,P,v,delta
    history=[];opt=torch.optim.Adam([raw],lr=.025);start=time.monotonic()
    for i in range(steps):
        opt.zero_grad();changed,G,P,v,delta=evaluate();box=bounds(m.project(v))
        center=((box[:,:2]-target[:,:2])/20).square().mean()
        extent=((box[:,2:]-target[:,2:])/30).square().mean()
        correction=P[:,17]-P0[:,17]
        depth=((correction@m.camR[2])/.03).square().mean()
        smooth=(torch.diff(correction,n=2,dim=0)*24**2/10).square().mean()if len(local)>2 else torch.tensor(0.)
        angular=(torch.diff(delta,n=2,dim=0)*24**2/100).square().mean()if len(local)>2 else torch.tensor(0.)
        loss=center+.25*extent+.02*depth+.03*delta.square().mean()+.1*smooth+.1*angular
        assert torch.isfinite(loss);loss.backward();opt.step()
        if i in [0,steps//2-1,steps-1]:
            row=dict(step=i,loss=float(loss.detach()),center=float(center.detach()),extent=float(extent.detach()),depth=float(depth.detach()))
            history.append(row);print(tag,row,flush=True)
    with torch.no_grad():changed,G,P,v,delta=evaluate();_,_,points,_=m.evaluate(changed,root)
    env=(B.abs().sum(-1)>0).numpy().astype(float)
    result=dict(local=changed.numpy(),R=G.numpy(),position=P.numpy(),points=points.numpy(),fps=24,envelope=env,delta=delta.numpy())
    np.savez_compressed(OUT/(tag+'.npz'),**result)
    old.save(OUT/(tag+'-optimization.json'),dict(history=history,seconds=time.monotonic()-start,final_bounds=bounds(m.project(v)).tolist()))
    return result

def prepare():
    OUT.mkdir(exist_ok=False)
    paths=[Path(__file__),Path(old.__file__),Path(prior.__file__),Path(face.__file__),BASE,old.GLB,old.RIG,old.CAMERA,old.SOURCE,old.OUT/'annotations.json']
    paths += [face.OUT/f'source-{f:03d}.png'for f in FRAMES]
    old.save(OUT/'protocol.json',dict(hashes={str(p.relative_to(ROOT)):old.digest(p)for p in paths},
        path='Experimental video reconstruction, same Salvage one-shot fall and SkinTokens character',
        hypothesis='A fixed-length neck swing can improve original-image head placement while exactly preserving the saved global head orientation.',
        budget='Three 220-step known-neck controls, then one300-step real fit; no sweep. Local CPU and Blender diagnostics, no new fal/GPU inference.',
        fixed='Head global orientations, all bone lengths, root and non-neck/head local rotations. All joint positions except Head remain fixed; unchanged skin. Neck local rotation changes and Head local rotation compensates to preserve facing.',
        parameters='Neck correction rotvec knots38,45,49,53,57,64,68 with endpoints zero; interior norms strictly less than1.2rad. Smoothstep interpolation. Original facing estimate also returns to baseline at38,68.',
        observations='Original source head-component bounding box center/extent at45,49,53,57,64 in native1280x720. No heldout labels in objective. Head shape and camera remain assumptions.',
        objective='Center squared error /20px weight1, extent /30px weight.25, depth displacement /.03rig units weight.02, rotation prior.03, correction acceleration.1, angular acceleration.1.',
        control='Known neck swings on neutral, forward_reach and saved landing pose, with exact global head orientation held. Recover projected mesh head bounds; require mean head-position error below .008rig units and improved from seed.',
        evaluation='Compare prior facing estimate and curve baseline on original fit/heldout landmarks, raw raster bbox placement, normalized structural score, exact head global rotation, body/hands and bone lengths, neck/head strain and motion, both-view mesh review.',
        limits='Fixed neck base and short neck-to-head segment may make source placement unreachable. No bone scaling, free head translation, torso compensation, skin repair, export or default promotion.'))

def run():
    for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert old.digest(ROOT/p)==h,p
    assert not (OUT/'placement.npz').exists();torch.set_num_threads(2)
    r,c,_,_=old.read_inputs();m=old.Model(r,c);saved=np.load(BASE)
    known=np.load(ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz')
    control=[];ids=np.flatnonzero(r.weights.argmax(1)==17)
    coeff=r.weights[:,:,None]*(r.verts_arm[:,None,:]-r.heads[None,:,:])
    for n,(name,swing)in enumerate([('neutral',[.3,-.25,0]),('forward_reach',[-.25,.3,.05]),('landing',[.2,.3,-.05])]):
        local=saved['local'][53:54].copy()if name=='landing'else known['local'][list(known['labels']).index(name)][None].copy()
        root=saved['position'][53:54,0]if name=='landing'else r.heads[0][None]
        with torch.no_grad():G,P,pts,_=m.evaluate(torch.tensor(local),torch.tensor(root))
        initial=dict(local=local,R=G.numpy(),position=P.numpy(),points=pts.numpy())
        true=local.copy();true[:,16]=Rotation.from_rotvec(swing).as_matrix()@true[:,16]
        neck=G.numpy()[:,11]@true[:,16];true[:,17]=np.swapaxes(neck,-1,-2)@G.numpy()[:,17]
        with torch.no_grad():tg,tp,_,_=m.evaluate(torch.tensor(true),torch.tensor(root));v=m.skin(tg,tp,torch.tensor(coeff[ids]),torch.tensor(r.weights[ids]));target=bounds(m.project(v))[0].numpy()
        result=solve(m,initial,{0:target},np.ones((1,1)),f'control_{name}',220)
        row=dict(name=name,initial_head_position_error=float(np.linalg.norm(P.numpy()[0,17]-tp.numpy()[0,17])),final_head_position_error=float(np.linalg.norm(result['position'][0,17]-tp.numpy()[0,17])),head_orientation_max_error=float(abs(result['R'][:,17]-G.numpy()[:,17]).max()))
        control.append(row)
    old.save(OUT/'controls.json',control);print(control,flush=True)
    assert np.mean([r['final_head_position_error']for r in control])<.008
    assert all(r['final_head_position_error']<r['initial_head_position_error']for r in control),'Neck recovery failed; stop'
    fit_saved()

def fit_saved():
    for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert old.digest(ROOT/p)==h,p
    assert not (OUT/'placement.npz').exists()
    control=json.loads((OUT/'controls.json').read_text())
    assert np.mean([r['final_head_position_error']for r in control])<.008
    assert all(r['final_head_position_error']<r['initial_head_position_error']for r in control)
    torch.set_num_threads(2);r,c,_,_=old.read_inputs();m=old.Model(r,c);saved=np.load(BASE)
    targets={}
    for f in FRAMES:
        rgb=cv2.cvtColor(cv2.imread(str(face.OUT/f'source-{f:03d}.png')),cv2.COLOR_BGR2RGB);_,masks=components(rgb,'head');y,x=np.where(masks[0]);targets[f]=[(x.min()+x.max())/2,(y.min()+y.max())/2,x.max()-x.min(),y.max()-y.min()]
    targets={f:[float(x)for x in values]for f,values in targets.items()}
    old.save(OUT/'source-bounds.json',targets)
    solve(m,{k:saved[k]for k in saved.files},targets,face.basis(),'placement')

if __name__=='__main__':
    {'prepare':prepare,'run':run,'fit':fit_saved}[sys.argv[1]]()
