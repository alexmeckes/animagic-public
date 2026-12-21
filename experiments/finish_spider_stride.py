"""Shorter forward-spaced stride addresses forced knee routing and hip strain."""
from pathlib import Path
import sys, json, hashlib, shutil, time
import numpy as np
import torch
from scipy.interpolate import CubicSpline
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig
B = ROOT / 'experiments/out/spider_walk_v2/game-walk/smooth'
D = B.parent / 'clearance-body-stride'
D.mkdir(exist_ok=False)
(D / 'fit').mkdir()
r = load_rig(B / 'skintokens/calibrated/reimported-rig.npz')
baseline = np.load(B / 'fit/motion.npz')
targets = dict(np.load(B / 'contact-targets.npz'))
# New bounded hypothesis: foot-path reach caused the excessive hip bend.
center_y=(targets['target'][:-1,:,1].max(0)+targets['target'][:-1,:,1].min(0))/2
targets['target'][:,:,1]=center_y[None]+.8*(targets['target'][:,:,1]-center_y[None])
targets['target'][:,[0,4],1]-=.025
targets['speed']=targets['speed']*.8
N = len(baseline['angles']) - 1
fps = int(baseline['fps'])
duration = N/fps
phase = np.arange(N)/N
qref = baseline['angles'][:-1].copy()
source = np.load(B.parents[1] / 'video-guided/agent-finish/refined/fit/motion.npz')
# Periodic broad body orientation from the prior source fit, modestly amplified.
def basis(ph):
    return np.column_stack([np.ones(len(ph))] + [f(2*np.pi*k*ph) for k in (1,2) for f in (np.cos,np.sin)])
bodycoef = np.linalg.lstsq(basis(np.arange(11)/11), source['angles'][16:27,0], rcond=None)[0]
body = basis(phase) @ bodycoef
qref[:,0] = body.mean(0) + 3*(body-body.mean(0))
root = np.zeros((N,3))
# Explicitly authored gait-coupled bob and lateral sway, not measured source depth.
root[:,0] = .003*np.sin(2*np.pi*phase)
root[:,2] = .004*(1-np.cos(4*np.pi*phase))/2
chains = np.array([[r.bone_names.index(f'bone_{n+k}') for k in range(4)] for n in [27,31,35,39,11,15,19,23]])
active = chains[:,:3].ravel()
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
protocol = dict(hypothesis='Maintain sole goals while separating neighboring leg chains; restore restrained body rhythm without changing skin or rig.',
    baseline_sha256=hashlib.sha256((B/'spider-walk.glb').read_bytes()).hexdigest(),
    motion_sha256=hashlib.sha256((B/'fit/motion.npz').read_bytes()).hexdigest(),
    authored=dict(body_rotation='Two-harmonic periodic prior source fit, variation amplified 3x', lateral_sway_amplitude=.003, bob_range=.004,
                  sole_targets='Stride shortened to 80%, front feet moved 0.025 forward; same stance schedule and sole orientation', clearance='Capsule soft constraints; independently checked by triangle intersections'),
    budget='One new 450-iteration stride-reach trial after periodic correction cleared intersections but failed hip strain (max1.699). No skin edits; preserve both failed fits. Add actual-surface strain penalty.',
    acceptance=dict(leg_triangle_crossings=0, stance_slip_p95=.035, floor_min=-.008, edge_ratio_p99=1.2, edge_ratio_max=1.6, seam_velocity_max=.1),
    scope='All eight existing leg chains; body rhythm is assisted styling, not new video reconstruction.')
(D/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
torch.set_num_threads(4)
t=lambda x: torch.tensor(x,dtype=torch.float64)
qbase=t(qref); hd=t(r.heads); trans=t(root); weights=t(r.weights[allix]); vertices=t(r.verts_arm[allix]); goal=t(goals); support=t(stance)
curve_basis=t(np.column_stack([np.ones(N)]+[f(2*np.pi*k*phase) for k in range(1,7) for f in (np.cos,np.sin)]))
param=torch.nn.Parameter(torch.zeros((13,len(active),3),dtype=torch.float64))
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
    # Fix the collision-routing ambiguity: middle-front knee passes above front knee.
    lane=torch.relu(.095-(pos[:,chains[1,1],2]-pos[:,chains[0,1],2])).square().mean()
    ratio=(v[:,edges[:,0]]-v[:,edges[:,1]]).square().sum(-1).clamp_min(1e-12).sqrt()/t(edge_rest)[None]
    strain=torch.relu(ratio-1.45).square().sum(1).mean()
    loss=contact+30*clearance(pos)+.03*lane+.00008*(q-qbase).square().mean()+.5*acc.square().mean()+5*torch.relu(-v[:,:,2]).square().mean()+.02*strain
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
