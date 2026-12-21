"""Authored reach/catch/collapse motion, followed by one bounded video fit."""
from pathlib import Path
import sys,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import salvage_procedural_fall as prior
from salvage_procedural_fall import old,DT,rx,rz,unit,rotframe,blendrotation
OUT=ROOT/'experiments/out/salvage_collapse_fall'
SPEC=[('heading',-15,25,0),('start_x',-.08,.08,0),('start_y',-.06,.08,.025),('travel',-.10,.02,-.04),
      ('timing',-2,2,0),('reach',.09,.19,.14),('spread',.17,.24,.19),
      ('collapse_height',.19,.23,.20),('collapse_pitch',94,106,100),('head_impact',55,80,65),
      ('kick',25,55,40),('rebound',.005,.03,.015)]
LOW=torch.tensor([x[1]for x in SPEC],dtype=DT);HIGH=torch.tensor([x[2]for x in SPEC],dtype=DT)
DEFAULT=np.array([x[3]for x in SPEC]);NAMES=[x[0]for x in SPEC]
class Template(prior.Template):
    def generate(self,params,times):
        if params.ndim==1:params=params[None]
        C=len(params);T=len(times);tt=torch.tensor(times,dtype=DT)[None].expand(C,-1)
        p={n:params[:,i]for i,n in enumerate(NAMES)};const=lambda x:torch.ones(C,dtype=DT)*x
        knots=torch.stack([const(x)+(p['timing']if 28<=x<=68 else 0)for x in [0,15,28,38,45,49,53,58,68,90,119]],1)
        def curve(vals,t=tt):
            assert len(vals)==11
            y=torch.stack([v if isinstance(v,torch.Tensor)else const(v)for v in vals],1)
            h=knots[:,1:]-knots[:,:-1];d=(y[:,1:]-y[:,:-1])/h
            # Shape-preserving Hermite curves carry velocity across monotonic phases.
            a,b=d[:,:-1],d[:,1:];same=a*b>0;den=a+b
            mid=torch.where(same,2*a*b/torch.where(same,den,torch.ones_like(den)),torch.zeros_like(a))
            slopes=torch.cat([torch.zeros(C,1,dtype=DT),mid,torch.zeros(C,1,dtype=DT)],1)
            i=(t[:,:,None]>=knots[:,None,1:]).sum(-1).clamp(max=9)
            gather=lambda x:torch.gather(x,1,i)
            hh=gather(h);u=((t-gather(knots))/hh).clamp(0,1)
            return (2*u**3-3*u*u+1)*gather(y)+(u**3-2*u*u+u)*hh*gather(slopes)+(-2*u**3+3*u*u)*torch.gather(y,1,i+1)+(u**3-u*u)*hh*torch.gather(slopes,1,i+1)
        rad=np.pi/180;yaw=rz(p['heading']*rad)[:,None].expand(-1,T,-1,-1)
        progress=curve([0,.1,.2,.35,.6,.8,.96,1,1,1,1]);xy=torch.stack([torch.zeros_like(progress),p['travel'][:,None]*progress,torch.zeros_like(progress)],-1)
        root=(yaw@xy[...,None])[...,0]+torch.stack([p['start_x'],p['start_y'],const(0)],-1)[:,None]
        root=torch.stack([root[...,0],root[...,1],curve([.331,.331,.331,.33,.30,.265,p['collapse_height'],p['collapse_height']+.003,p['collapse_height']+p['rebound'],p['collapse_height'],p['collapse_height']])],-1)
        pitch=curve([0,2,7,30,62,78,p['collapse_pitch'],p['collapse_pitch']-3,88,100,100])*rad
        head=curve([0,0,3,8,22,38,p['head_impact'],p['head_impact']*.85,8,20,20])*rad
        globals={0:yaw@rx(pitch),9:yaw@rx(pitch),10:yaw@rx(pitch),11:yaw@rx(pitch),16:yaw@rx(.6*pitch+.4*head),17:yaw@rx(head)}
        for side,j in [(1,1),(-1,5)]:
            lt=tt if side==1 else tt-1.0
            thigh=curve([0,-8 if side==1 else 8,0,15,55,85,95,82,70,68,68],lt)*rad
            knee=curve([0,12,6,18,20,p['kick']*.7,p['kick'],p['kick']*.5,18,20,20],lt)*rad
            foot=curve([0,0,0,12,40,65,85,80,70,70,70],lt)*rad
            globals[j]=yaw@rx(thigh);globals[j+1]=yaw@rx(thigh+knee);globals[j+2]=yaw@rx(foot);globals[j+3]=globals[j+2]
        G=[];P=[];reach_errors=[]
        for j,parent in enumerate(self.rig.parents):
            position=root if parent<0 else P[parent]+(G[parent]@(self.h[j]-self.h[parent])[:,None])[...,0]
            if j in [13,19]:
                side=1 if j==13 else -1
                xx=curve([side*.20,side*.20,side*.21,side*p['spread'],side*p['spread'],side*p['spread'],side*p['spread'],side*p['spread'],side*p['spread'],side*p['spread'],side*p['spread']])
                # Reach precedes contact; the torso travels onto the catching hands.
                yy=curve([-.02,-.01,-.10,-.18-p['reach'],-.27-p['reach'],p['travel']-.24-p['reach'],p['travel']-.26-p['reach'],p['travel']-.26-p['reach'],p['travel']-.24-p['reach'],p['travel']-.26-p['reach'],p['travel']-.26-p['reach']])
                zz=curve([.35,.34,.38,.48,.26,.115,.034,.034,.05,.034,.034])
                target=(yaw@torch.stack([xx,yy,torch.zeros_like(xx)],-1)[...,None])[...,0]+torch.stack([p['start_x'],p['start_y'],const(0)],-1)[:,None]
                target=torch.stack([target[...,0],target[...,1],zz],-1)
                upper=self.h[j+1]-self.h[j];fore=self.h[j+2]-self.h[j+1];a=torch.linalg.norm(upper);b=torch.linalg.norm(fore)
                direction=target-position;distance=torch.linalg.norm(direction,dim=-1);axis=unit(direction);d=distance.clamp(min=float(abs(a-b))+.001,max=float(a+b)-.001)
                reach_errors.append(torch.relu(distance-(a+b)));along=(a*a-b*b+d*d)/(2*d);height=torch.sqrt((a*a-along*along).clamp_min(1e-8))
                # Low/outward elbows allow collapse instead of a rigid plank.
                polelocal=torch.stack([torch.ones_like(tt)*side*.65,torch.ones_like(tt)*.4,curve([0,0,-.1,-.3,-.4,-.45,-.45,-.45,-.4,-.45,-.45])],-1)
                pole=(yaw@polelocal[...,None])[...,0];perp=unit(pole-(pole*axis).sum(-1,keepdim=True)*axis)
                elbow=position+axis*along[...,None]+perp*height[...,None];wrist=position+axis*d[...,None]
                normal=unit(torch.linalg.cross(elbow-position,wrist-elbow,dim=-1));restnormal=unit(torch.linalg.cross(upper,fore,dim=-1))
                globals[j]=rotframe(elbow-position,normal)@rotframe(upper,restnormal).T
                globals[j+1]=rotframe(wrist-elbow,normal)@rotframe(fore,restnormal).T
                # Rest fingers extend sideways (±X); rotate them forward (−Y), palm plane horizontal.
                flat=yaw@rz(const(-side*90)*rad)[:,None]
                weight=curve([0,0,.2,.7,.9,1,1,1,1,1,1]);globals[j+2]=blendrotation(globals[j+1],flat,weight)
            g=globals[j]if j in globals else G[parent];G.append(g);P.append(position)
        G=torch.stack(G,2);P=torch.stack(P,2)
        local=torch.stack([G[:,:,j]if parent<0 else G[:,:,parent].transpose(-1,-2)@G[:,:,j]for j,parent in enumerate(self.rig.parents)],2)
        return local,G,P,torch.stack(reach_errors,-1)

def save_motion(model,p,name):
    with torch.no_grad():local,G,P,points,_,reach=model.evaluate(torch.tensor(p,dtype=DT),np.arange(120))
    np.savez_compressed(OUT/(name+'.npz'),local=local[0].numpy(),R=G[0].numpy(),position=P[0].numpy(),points=points[0].numpy(),fps=24,parameters=p,unreachable=reach[0].numpy())

def prepare():
    OUT.mkdir(exist_ok=False)
    old.save(OUT/'protocol.json',dict(hypothesis='Authored reach before hand catch, elbow collapse and delayed leg kick correct the rigid lowering prior.',budget='One authored seed, at most one evidence-based authoring repair; only if reviewed, one160-step bounded fit from that seed. No random sweep.',path='Video-conditioned authored motion on original Salvage SkinTokens binding; local CPU synthesis/fitting and Blender rendering/bake, no new remote inference.',observed='Original fit video labels and source frames; camera fixed.',priors='Phase sequence, palm-forward orientation, elbow pole, leg kick, hidden motion and terminal hold are authored.',unknown='True hidden depth, anatomical hand roll, dynamic support and independent generalization.',parameters=SPEC,hashes={str(p.relative_to(ROOT)):old.digest(p) for p in [old.SOURCE,old.CAMERA,old.RIG,old.GLB,old.OUT/'annotations.json',prior.OUT/'candidate.npz',prior.BASE,Path(prior.__file__)]}))
    r,c,_,_=old.read_inputs();m=Template(r,c);save_motion(m,DEFAULT,'default')

class Objective:
    def __init__(self,m):
        self.m=m;rows=[x for x in json.loads((old.OUT/'annotations.json').read_text())['labels']if x['split']=='fit']
        self.times=np.unique(np.r_[np.arange(0,120,3),[x['frame']for x in rows]])
        self.fi=[list(self.times).index(x['frame'])for x in rows];self.ji=[m.m.point_names.index(x['point'])for x in rows]
        self.target=torch.tensor([x['uv']for x in rows],dtype=DT);self.sigma=torch.tensor([x['sigma_px']for x in rows],dtype=DT)
    def loss(self,p):
        _,_,_,points,v,reach=self.m.evaluate(p,self.times);uv=self.m.m.project(points)[:,self.fi,self.ji]
        obs=(torch.sqrt(1+((uv-self.target)/self.sigma[None,:,None]).square())-1).mean()
        floor=(torch.relu(-v[...,2])/.02).square().mean();feasible=(reach/.025).square().mean()
        regular=(((p-torch.tensor(DEFAULT))/(HIGH-LOW))**2).mean()
        return obs+3*floor+.5*feasible+.15*regular

def fit():
    assert json.loads((OUT/'seed-review.json').read_text())['fit_allowed']
    assert not (OUT/'candidate.npz').exists();torch.set_num_threads(2)
    r,c,_,_=old.read_inputs();m=Template(r,c);objective=Objective(m)
    u=(DEFAULT-LOW.numpy())/(HIGH-LOW).numpy();raw=torch.tensor(np.log(u/(1-u)),dtype=DT,requires_grad=True);opt=torch.optim.Adam([raw],lr=.035);hist=[]
    old.save(OUT/'fit-protocol.json',dict(solver_sha256=old.digest(__file__),seed_sha256=old.digest(OUT/'default.npz'),steps=160,objective='robust fit landmarks +3 sampled floor +.5 unreachable arm targets +.15 normalized seed parameter departure; no held-out labels used',parameters=SPEC))
    for step in range(160):
        opt.zero_grad();p=LOW+(HIGH-LOW)*torch.sigmoid(raw);loss=objective.loss(p);loss.backward();opt.step()
        if step%40==0:print(step,float(loss.detach()),flush=True)
        hist.append(float(loss.detach()))
    p=(LOW+(HIGH-LOW)*torch.sigmoid(raw)).detach().numpy();save_motion(m,p,'candidate');old.save(OUT/'fit.json',dict(parameters=p.tolist(),loss_history=hist))
if __name__=='__main__':prepare()if sys.argv[1]=='prepare'else fit()
