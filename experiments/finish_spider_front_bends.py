"""Stabilize front-leg bend planes without changing torso or foot trajectories."""
from pathlib import Path
import sys, json, hashlib, shutil, time
import numpy as np
import torch
from scipy.interpolate import CubicSpline
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig
B = ROOT / 'experiments/out/spider_walk_v2/game-walk/clearance-body-stride'
D = B.parent / 'stable-front-bends'
D.mkdir(exist_ok=False)
(D / 'fit').mkdir()
r = load_rig(B / 'skintokens/calibrated/reimported-rig.npz')
baseline = np.load(B / 'fit/motion.npz')
targets = dict(np.load(B / 'contact-targets.npz'))
N = len(baseline['angles']) - 1
fps = int(baseline['fps'])
duration = N/fps
phase = np.arange(N)/N
qref = baseline['angles'][:-1].copy()
root = baseline['root'][:-1].copy()
chains = np.array([[r.bone_names.index(f'bone_{n+k}') for k in range(4)] for n in [27,31,35,39,11,15,19,23]])
front = np.array([0,1,4,5])
active = chains[front,:3].ravel()
sole = targets['sole_indices']
sole_goal = CubicSpline(np.arange(len(targets['target']))/30, targets['target'], axis=0, bc_type='periodic')(np.arange(N)/fps)
offsets = r.verts_arm[sole] - r.verts_arm[sole].mean(1)[:,None]
goals = sole_goal[:,:,None] + offsets[None]
stance = ((phase[:,None] - targets['stance_start'][None])%1) < float(targets['duty'])
allix = np.arange(len(r.verts_arm))
edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0)
edge_rest=np.linalg.norm(r.verts_world[edges[:,0]]-r.verts_world[edges[:,1]],axis=-1)
good=edge_rest>1e-7;edges=edges[good];edge_rest=edge_rest[good]
solemap = np.searchsorted(allix, sole)
pairs = np.array([(i,i+1) for i in (0,1,2,4,5,6)])
protocol = dict(hypothesis='The clearance fit used excessive knee swivel. Stabilize four front bend planes while freezing body, rear legs, timing and sole targets.',
    baseline_sha256=hashlib.sha256((B/'spider-walk.glb').read_bytes()).hexdigest(),
    motion_sha256=hashlib.sha256((B/'fit/motion.npz').read_bytes()).hexdigest(),
    authored=dict(pole_reference='Fixed body-local mean bend direction per front leg, projected normal to each current hip-ankle axis', sole_targets='Unchanged from prior stride candidate', body='Exactly frozen to prior body motion'),
    budget='One 450-iteration front-leg-only fit; one targeted follow-up only for a measured residual.',
    acceptance=dict(leg_triangle_crossings=0, stance_slip_p95=.035, floor_min=-.008, edge_ratio_p99=1.2, edge_ratio_max=1.6, seam_velocity_max=.1, affected_knee_swivel_reduction_fraction=.35),
    scope='Four front leg chains only, including front-adjacent legs; existing mesh, SkinTokens rig and weights unchanged.')
(D/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
torch.set_num_threads(4)
t=lambda x: torch.tensor(x,dtype=torch.float64)
qbase=t(qref); hd=t(r.heads); trans=t(root); weights=t(r.weights[allix]); vertices=t(r.verts_arm[allix]); goal=t(goals); support=t(stance)
curve_basis=t(np.column_stack([np.ones(N)]+[f(2*np.pi*k*phase) for k in range(1,7) for f in (np.cos,np.sin)]))
param=torch.nn.Parameter(torch.zeros((13,len(active),3),dtype=torch.float64))
# A fixed pole in the moving body frame removes the free knee-swivel mode.
p0=baseline['position'][:-1,chains[front]]
axis=p0[:,:,2]-p0[:,:,0];axis/=np.linalg.norm(axis,axis=-1,keepdims=True)
pole=p0[:,:,1]-p0[:,:,0];pole-=(pole*axis).sum(-1,keepdims=True)*axis
pole/=np.linalg.norm(pole,axis=-1,keepdims=True)
local_pole=np.einsum('fji,flj->fli',baseline['R'][:-1,0],pole).mean(0)
local_pole/=np.linalg.norm(local_pole,axis=-1,keepdims=True)
pole_world=t(np.einsum('fij,lj->fli',baseline['R'][:-1,0],local_pole))
fractions=t(np.linspace(0,1,13)); radii=t([.036,.034,.030]); start=time.time()
def evaluate():
    q=qbase.clone();q[:,active]=q[:,active]+.7*torch.tanh(torch.einsum('fk,kbj->fbj',curve_basis,param))
    ax,ay,az=q.unbind(-1);cx,sx=ax.cos(),ax.sin();cy,sy=ay.cos(),ay.sin();cz,sz=az.cos(),az.sin();z=torch.zeros_like(ax);o=torch.ones_like(ax)
    rx=torch.stack([o,z,z,z,cx,-sx,z,sx,cx],-1).reshape(N,r.n_bones,3,3)
    ry=torch.stack([cy,z,sy,z,o,z,-sy,z,cy],-1).reshape(N,r.n_bones,3,3)
    rz=torch.stack([cz,-sz,z,sz,cz,z,z,z,o],-1).reshape(N,r.n_bones,3,3)
    local=rz@ry@rx; rotations=[]; positions=[]
    for j,p in enumerate(r.parents):
        if p<0: rotations.append(local[:,j]);positions.append(hd[j].expand(N,3)+trans)
        else: rotations.append(rotations[p]@local[:,j]);positions.append(positions[p]+torch.einsum('fij,j->fi',rotations[p],hd[j]-hd[p]))
    rot=torch.stack(rotations,1);pos=torch.stack(positions,1)
    v=torch.einsum('fbik,vbk,vb->fvi',rot,vertices[:,None]-hd[None],weights)+torch.einsum('fbi,vb->fvi',pos,weights)
    return q,rot,pos,v
def clearance(pos):
    joints=pos[:,chains];a=joints[:,:,:3].clone();b=joints[:,:,1:]
    # Avoid penalizing neighboring attachment regions inside the torso.
    a[:,:,0]=.75*a[:,:,0]+.25*b[:,:,0]
    points=a[:,:,:,None]+(b-a)[:,:,:,None]*fractions[None,None,None,:,None]
    losses=[]
    for reverse in (False,True):
        left,right=(pairs[:,1],pairs[:,0]) if reverse else (pairs[:,0],pairs[:,1])
        p=points[:,left].reshape(N,len(pairs),39,3)
        aa=a[:,right]; d=b[:,right]-aa
        diff=p[:,:,:,None]-aa[:,:,None]
        u=((diff*d[:,:,None]).sum(-1)/d.square().sum(-1)[:,:,None]).clamp(0,1)
        dist=(diff-u[:,:,:,:,None]*d[:,:,None]).square().sum(-1).clamp_min(1e-12).sqrt()
        radius=radii.repeat_interleave(13)[:,None]+radii[None]+.006
        losses.append(torch.relu(radius[None,None]-dist).square().mean())
    return sum(losses)
opt=torch.optim.LBFGS([param],lr=.8,max_iter=450,max_eval=600,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12)
calls=0
def closure():
    global calls
    opt.zero_grad();q,rot,pos,v=evaluate()
    contact=((v[:,solemap]-goal).square().sum(-1).mean(-1)*(1+7*support)).mean()
    acc=q.roll(1,0)-2*q+q.roll(-1,0)
    joints=pos[:,chains[front]]
    axis=joints[:,:,2]-joints[:,:,0];axis=axis/axis.square().sum(-1,keepdim=True).sqrt()
    pole=pole_world-(pole_world*axis).sum(-1,keepdim=True)*axis
    pole=pole/pole.square().sum(-1,keepdim=True).sqrt()
    normal=torch.cross(axis,pole,dim=-1)
    knee=joints[:,:,1]-joints[:,:,0]
    plane=(knee*normal).sum(-1).square().mean()+torch.relu(.025-(knee*pole).sum(-1)).square().mean()
    ratio=(v[:,edges[:,0]]-v[:,edges[:,1]]).square().sum(-1).clamp_min(1e-12).sqrt()/t(edge_rest)[None]
    strain=torch.relu(ratio-1.45).square().sum(1).mean()
    loss=contact+30*clearance(pos)+.3*plane+.00008*(q-qbase).square().mean()+.5*acc.square().mean()+5*torch.relu(-v[:,:,2]).square().mean()+.02*strain
    loss.backward();calls+=1
    if calls%100==0:print(calls,float(loss.detach()),'seconds',time.time()-start,flush=True)
    return loss
opt.step(closure)
with torch.no_grad(): q,rot,pos,low=[x.numpy() for x in evaluate()]
v=np.zeros((N,len(r.verts_arm),3))
for j in range(r.n_bones):v+=r.weights[:,j][None,:,None]*(np.einsum('fij,vj->fvi',rot[:,j],r.verts_arm-r.heads[j])+pos[:,j,None])
close=lambda x:np.concatenate([x,x[:1]])
np.savez_compressed(D/'fit/motion.npz',R=close(rot),position=close(pos),angles=close(q),root=close(root),frames=np.arange(N+1),fps=fps)
np.savez_compressed(D/'fit/evaluated.npz',vertices=close(v),faces=r.faces,frames=np.arange(N+1),fps=fps)
shutil.copytree(B/'skintokens',D/'skintokens')
(D/'godot_check').mkdir()
for name in ('sample.gd','project.godot'):shutil.copy2(B/'godot_check'/name,D/'godot_check'/name)
np.savez_compressed(D/'contact-targets.npz',**targets)
report=dict(seconds=time.time()-start,calls=calls,max_leg_edit_degrees=float(np.degrees(abs(q[:,active]-qref[:,active]).max())),
            body_rotation_range_degrees=np.degrees(np.ptp(q[:,0],axis=0)).tolist(), root_translation_range=np.ptp(root,axis=0).tolist(),
            sole_target_error_max=float(np.linalg.norm(v[:,sole].mean(2)-sole_goal,axis=-1).max()))
(D/'fit/metrics.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
