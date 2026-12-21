"""Bounded whole-action template search. No per-frame independent bone fitting."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch,cv2
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from experiments import salvage_landmark_fall as old
from experiments.salvage_head_structure import Renderer
from experiments.review_h3_fall import foreground
from animagic.stages.ik import axis_angle_to_matrix
OUT=ROOT/'experiments/out/salvage_procedural_fall'
BASE=ROOT/'experiments/out/salvage_curve_fall/candidate.npz'
DT=torch.float64
SPEC=[('heading',-25,40,10),('start_x',-.10,.10,0),('start_y',-.07,.10,.015),
 ('travel',-.12,.12,.01),('side_drift',-.07,.07,0),('reach_frame',37,44,41),
 ('impact_frame',49,56,53),('settle_frame',84,96,90),('impact_pitch',75,100,88),
 ('settle_pitch',75,95,85),('impact_height',.17,.26,.205),('settle_height',.15,.23,.19),
 ('flight_lift',-.05,.04,-.015),('hand_spread',.17,.27,.21),('hand_reach',.36,.51,.44),
 ('elbow_out',.3,1.,.65),('leg_lift',0,45,20),('knee_bend',10,65,35),
 ('head_bow',30,75,55),('rebound',0,.05,.02),('spine_curl',-10,20,3),('leg_stagger',-3,3,0)]
LOW=torch.tensor([x[1]for x in SPEC],dtype=DT);HIGH=torch.tensor([x[2]for x in SPEC],dtype=DT)
DEFAULT=np.array([x[3]for x in SPEC]);NAMES=[x[0]for x in SPEC]

def unit(x):return torch.nn.functional.normalize(x,dim=-1,eps=1e-9)
def rx(a):return axis_angle_to_matrix(torch.stack([a,torch.zeros_like(a),torch.zeros_like(a)],-1))
def rz(a):return axis_angle_to_matrix(torch.stack([torch.zeros_like(a),torch.zeros_like(a),a],-1))
def rotframe(axis,normal):
    x=unit(axis);z=unit(normal-(normal*x).sum(-1,keepdim=True)*x);y=unit(torch.linalg.cross(z,x,dim=-1))
    return torch.stack([x,y,z],-1)
def blendrotation(a,b,w):
    raw=(1-w[...,None,None])*a+w[...,None,None]*b
    x=unit(raw[...,0]);y=unit(raw[...,1]-(raw[...,1]*x).sum(-1,keepdim=True)*x)
    return torch.stack([x,y,torch.linalg.cross(x,y,dim=-1)],-1)

class Template:
    def __init__(self,r,cam):
        self.rig=r;self.m=old.Model(r,cam);self.h=torch.tensor(r.heads,dtype=DT)
        coeff=r.weights[:,:,None]*(r.verts_arm[:,None,:]-r.heads[None,:,:])
        dom=r.weights.argmax(1)
        selected=np.unique(np.r_[np.linspace(0,len(dom)-1,180,dtype=int),*[np.flatnonzero(dom==j)[::12]for j in [3,4,7,8,15,21]]])
        self.selected=selected;self.coeff=torch.tensor(coeff[selected]);self.weights=torch.tensor(r.weights[selected]);self.dom=dom[selected]
        self.groups={n:np.flatnonzero(np.isin(self.dom,ids))for n,ids in [('Lhand',[15]),('Rhand',[21]),('feet',[3,4,7,8])]}
    def generate(self,params,times):
        if params.ndim==1:params=params[None]
        C=len(params);T=len(times);tt=torch.tensor(times,dtype=DT)[None].expand(C,-1)
        p={n:params[:,i]for i,n in enumerate(NAMES)}
        const=lambda x:torch.ones(C,dtype=DT)*x
        knots=torch.stack([const(0),const(28),p['reach_frame'],p['impact_frame'],p['impact_frame']+8,p['impact_frame']+15,p['impact_frame']+23,p['settle_frame'],const(119)],1)
        def curve(vals,t=tt):
            assert len(vals)==9
            values=torch.stack([v if isinstance(v,torch.Tensor)else const(v)for v in vals],1)
            u=((t[:,:,None]-knots[:,None,:-1])/(knots[:,None,1:]-knots[:,None,:-1])).clamp(0,1);s=u*u*(3-2*u)
            return values[:,:1]+(s*(values[:,1:]-values[:,:-1])[:,None]).sum(-1)
        rad=np.pi/180;yaw=rz(p['heading']*rad)[:,None].expand(-1,T,-1,-1)
        progress=curve([0,0,.35,.65,.72,.85,1,1,1])
        xy=torch.stack([p['side_drift'][:,None]*progress,p['travel'][:,None]*progress,torch.zeros_like(progress)],-1)
        root=(yaw@xy[...,None])[...,0]+torch.stack([p['start_x'],p['start_y'],const(0)],-1)[:,None]
        root=torch.stack([root[...,0],root[...,1],curve([float(self.h[0,2]),float(self.h[0,2]),.30+p['flight_lift'],p['impact_height'],p['settle_height'],p['settle_height']+p['rebound'],p['settle_height'],p['settle_height'],p['settle_height']])],-1)
        pitch=curve([0,8,45,p['impact_pitch'],p['settle_pitch'],p['settle_pitch']-12,p['settle_pitch'],p['settle_pitch'],p['settle_pitch']])*rad
        curl=curve([0,0,p['spine_curl']*.5,p['spine_curl'],p['spine_curl'],p['spine_curl'],p['spine_curl'],p['spine_curl'],p['spine_curl']])*rad
        headpitch=curve([0,3,15,p['head_bow'],p['head_bow']*.8,15,10,10,10])*rad
        # Absolute globals express coordinated anatomy independently of an old decoded pose.
        globals={0:yaw@rx(pitch),9:yaw@rx(pitch+curl/3),10:yaw@rx(pitch+curl*2/3),11:yaw@rx(pitch+curl),
                 16:yaw@rx(.65*(pitch+curl)+.35*headpitch),17:yaw@rx(headpitch)}
        for side,j in [(1,1),(-1,5)]:
            lt=tt if side==1 else tt-p['leg_stagger'][:,None]
            thigh=curve([0,0,25,p['impact_pitch']+p['leg_lift'],p['settle_pitch']+p['leg_lift']*.4,p['settle_pitch']-10,p['settle_pitch']-20,p['settle_pitch']-20,p['settle_pitch']-20],lt)*rad
            knee=curve([0,10,25,p['knee_bend'],p['knee_bend']*.6,20,10,10,10],lt)*rad
            foot=curve([0,0,20,80,80,80,75,75,75],lt)*rad
            globals[j]=yaw@rx(thigh);globals[j+1]=yaw@rx(thigh+knee);globals[j+2]=yaw@rx(foot);globals[j+3]=globals[j+2]
        G=[];P=[];reach_errors=[]
        for j,parent in enumerate(self.rig.parents):
            position=root if parent<0 else P[parent]+(G[parent]@(self.h[j]-self.h[parent])[:,None])[...,0]
            if j in [13,19]:
                side=1 if j==13 else -1
                # World-space hand plants stay fixed through support intervals.
                xx=curve([side*.22,side*.22,side*p['hand_spread'],side*p['hand_spread'],side*p['hand_spread'],side*p['hand_spread'],side*p['hand_spread'],side*p['hand_spread'],side*p['hand_spread']])
                yy=curve([-.04,-.05,p['travel']*.35-p['hand_reach']*.8,p['travel']*.65-p['hand_reach'],p['travel']*.65-p['hand_reach'],p['travel']*.65-p['hand_reach'],p['travel']*.65-p['hand_reach'],p['travel']*.65-p['hand_reach'],p['travel']*.65-p['hand_reach']])
                xx=xx+curve([0,0,p['side_drift']*.35,p['side_drift']*.65,p['side_drift']*.65,p['side_drift']*.65,p['side_drift']*.65,p['side_drift']*.65,p['side_drift']*.65])
                zz=curve([float(self.h[0,2])+.04,float(self.h[0,2])+.02,.21+p['flight_lift'],.032,.032,.08,.032,.032,.032])
                target=(yaw@torch.stack([xx,yy,torch.zeros_like(xx)],-1)[...,None])[...,0]+torch.stack([p['start_x'],p['start_y'],const(0)],-1)[:,None]
                target=torch.stack([target[...,0],target[...,1],zz],-1)
                upper=self.h[j+1]-self.h[j];fore=self.h[j+2]-self.h[j+1];a=torch.linalg.norm(upper);b=torch.linalg.norm(fore)
                direction=target-position;distance=torch.linalg.norm(direction,dim=-1);axis=unit(direction)
                d=distance.clamp(min=float(abs(a-b))+.001,max=float(a+b)-.001)
                reach_errors.append(torch.relu(distance-(a+b)))
                along=(a*a-b*b+d*d)/(2*d);height=torch.sqrt((a*a-along*along).clamp_min(1e-8))
                polelocal=torch.stack([side*p['elbow_out'],const(0),const(.5)],-1)[:,None].expand(-1,T,-1)
                pole=(yaw@polelocal[...,None])[...,0];perp=unit(pole-(pole*axis).sum(-1,keepdim=True)*axis)
                elbow=position+axis*along[...,None]+perp*height[...,None]
                wrist=position+axis*d[...,None]
                normal=unit(torch.linalg.cross(elbow-position,wrist-elbow,dim=-1))
                restnormal=unit(torch.linalg.cross(upper,fore,dim=-1))
                globals[j]=rotframe(elbow-position,normal)@rotframe(upper,restnormal).T
                globals[j+1]=rotframe(wrist-elbow,normal)@rotframe(fore,restnormal).T
                flat=curve([0,0,1,1,1,1,1,1,1]);globals[j+2]=blendrotation(globals[j+1],yaw,flat)
            g=globals[j]if j in globals else G[parent]
            G.append(g);P.append(position)
        G=torch.stack(G,2);P=torch.stack(P,2)
        local=torch.stack([G[:,:,j]if parent<0 else G[:,:,parent].transpose(-1,-2)@G[:,:,j]for j,parent in enumerate(self.rig.parents)],2)
        return local,G,P,torch.stack(reach_errors,-1)
    def evaluate(self,p,times):
        local,G,P,reach=self.generate(p,times);C,T=G.shape[:2]
        gf=G.reshape(-1,22,3,3);pf=P.reshape(-1,22,3)
        anchors=self.m.skin(gf,pf,self.m.coeff,self.m.weights).reshape(C,T,-1,3)
        points=torch.cat([P,anchors],2)
        samples=self.m.skin(gf,pf,self.coeff,self.weights).reshape(C,T,-1,3)
        return local,G,P,points,samples,reach

class Objective:
    def __init__(self,model):
        self.m=model
        rows=[x for x in json.loads((old.OUT/'annotations.json').read_text())['labels']if x['split']=='fit']
        self.times=np.unique(np.r_[np.arange(0,120,4),[x['frame']for x in rows]])
        self.fi=torch.tensor([list(self.times).index(r['frame'])for r in rows]);self.ji=torch.tensor([model.m.point_names.index(r['point'])for r in rows])
        self.target=torch.tensor([r['uv']for r in rows],dtype=DT);self.sigma=torch.tensor([r['sigma_px']for r in rows],dtype=DT)
    def loss(self,p):
        _,G,P,points,v,reach=self.m.evaluate(p,self.times)
        uv=self.m.m.project(points)[:,self.fi,self.ji]
        obs=(torch.sqrt(1+((uv-self.target)/self.sigma[None,:,None]).square())-1).mean((1,2))
        floor=(torch.relu(-v[...,2]).topk(12,dim=-1).values/.02).square().mean((1,2))
        params=p if p.ndim==2 else p[None];impact=params[:,NAMES.index('impact_frame')]
        t=torch.tensor(self.times)[None];contact=((t>=impact[:,None])&(t<=impact[:,None]+8))|(t>=impact[:,None]+23)
        heights=[];speeds=[]
        for name in ['Lhand','Rhand']:
            hand=v[:,:,self.m.groups[name]];z=hand[...,2].min(-1).values
            heights.append(((z/.025).square()*contact).sum(1)/contact.sum(1).clamp_min(1))
            speed=torch.linalg.norm(torch.diff(hand,dim=1)[...,:2],dim=-1)/(torch.tensor(np.diff(self.times),dtype=DT)[None,:,None]/24)
            valid=contact[:,1:]&contact[:,:-1];speeds.append(((speed/.25).square().mean(-1)*valid).sum(1)/valid.sum(1).clamp_min(1))
        handheight=torch.stack(heights).mean(0);slide=torch.stack(speeds).mean(0)
        reachcost=(reach/.04).square().mean((1,2))
        # Geometric floor and IK feasibility remain distinct from image agreement.
        total=obs+1.5*floor+.3*handheight+.08*slide+.3*reachcost
        return total,dict(observation=obs,floor=floor,hand_height=handheight,hand_slide=slide,reach=reachcost)

def save_motion(model,p,name):
    with torch.no_grad():local,G,P,points,_,_=model.evaluate(torch.tensor(p,dtype=DT),np.arange(120))
    np.savez_compressed(OUT/(name+'.npz'),local=local[0].numpy(),R=G[0].numpy(),position=P[0].numpy(),points=points[0].numpy(),fps=24,parameters=p)

def image_score(model,params,renderer,targets):
    times=sorted(targets)
    with torch.no_grad():_,G,P,_,_,_=model.evaluate(torch.tensor(params,dtype=DT),times)
    errors=[]
    for i,f in enumerate(times):
        v=renderer.vertices(G[0,i].numpy(),P[0,i].numpy());mask=renderer.render(v,False)>0;t=targets[f]
        errors.append(1-float((mask&t).sum()/max(1,(mask|t).sum())))
    return float(np.mean(errors)),errors

def prepare():
    OUT.mkdir(exist_ok=False)
    paths=[Path(__file__),Path(old.__file__),BASE,old.RIG,old.GLB,old.CAMERA,old.SOURCE,old.OUT/'annotations.json',ROOT/'experiments/head_mask_raster.cpp',ROOT/'experiments/out/salvage_head_structure/raster.dylib']
    old.save(OUT/'protocol.json',dict(hashes={str(p.relative_to(ROOT)):old.digest(p)for p in paths},
        path='Experimental video-conditioned procedural action fitting, Salvage forward fall one-shot',
        hypothesis='Whole-action candidates with meaningful timing/pose controls and analytic arm IK provide a better starting point than isolated repairs of decoded poses.',
        priors='Authored forward-fall phases, paired limb motion, world hand plants, head bow/recovery and a settled end. Hidden motion is synthesized from this action-specific prior; no claim of arbitrary-motion reconstruction.',
        budget='Default plus256 Sobol samples(seed23); numeric ranking; render top16 against source; refine best4 for180 Adam steps each; render/rank refined4. Fixed bounds and objective, no sweep until pass.',
        parameters=SPEC,score='Observation robust loss +1.5floor +.3handheight +.08hand slide +.3unreachable IK; rendered whole-body silhouette loss weight2 for shortlisting/final selection.',
        fixed='Original rig, skin and camera. Source fit labels only; heldout8,38,60,105 excluded from fitting and image scoring. Entire action may change; bone lengths fixed.',
        evaluation='Default template versus best candidate versus immutable curve baseline: original labels, source silhouettes, contacts, IK reach, full-mesh floor/strain, acceleration, ending, both-view actual mesh; verify Blender baked action samples.',
        services='Local CPU template/search/fitting plus Blender rendering and action bake. Existing SkinTokens binding reused. No new fal/GPU inference.',
        unknown='Camera validity, hidden-limb depth, source shape drift and novel-action generalization. Physical penalties do not constitute a dynamics simulation or skin qualification.'))

def run():
    for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert old.digest(ROOT/p)==h,p
    assert not (OUT/'candidate.npz').exists();torch.set_num_threads(2)
    rig,cam,_,_=old.read_inputs();m=Template(rig,cam);objective=Objective(m)
    # Verify procedural FK invariants before any search.
    with torch.no_grad():local,G,P,points,v,reach=m.evaluate(torch.tensor(DEFAULT),np.arange(120))
    err=float(abs(torch.linalg.det(G)-1).max());assert err<1e-8
    expected=np.linalg.norm(rig.heads[1:]-rig.heads[np.array(rig.parents[1:])],axis=-1)
    lengths=np.linalg.norm(P.numpy()[0][:,1:]-P.numpy()[0][:,np.array(rig.parents[1:])],axis=-1)
    assert abs(lengths-expected).max()<1e-8
    old.save(OUT/'generator-checks.json',dict(rotation_error=err,bone_length_error=float(abs(lengths-expected).max())))
    unit_samples=qmc.Sobol(len(SPEC),scramble=True,seed=23).random_base2(8);samples=LOW.numpy()+unit_samples*(HIGH-LOW).numpy();samples=np.vstack([DEFAULT,samples])
    values=[];terms=[]
    for a in range(0,len(samples),16):
        with torch.no_grad():loss,t=objective.loss(torch.tensor(samples[a:a+16],dtype=DT))
        values.extend(loss.tolist());terms.extend([{k:float(v[i])for k,v in t.items()}for i in range(len(loss))])
        if a%64==0:print('searched',a+len(loss),flush=True)
    np.savez_compressed(OUT/'search.npz',parameters=samples,loss=values)
    renderer=Renderer();renderer.labels[:]=1;targets={};cap=cv2.VideoCapture(str(old.SOURCE))
    for f in [0,15,30,45,53,68,90,118]:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,bgr=cap.read();assert ok
        mask=foreground(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));targets[f]=cv2.resize(mask,(640,360),interpolation=cv2.INTER_NEAREST).astype(bool)
    cap.release();short=[]
    for i in np.argsort(values)[:16]:
        score,per=image_score(m,samples[i],renderer,targets);short.append(dict(index=int(i),numeric=float(values[i]),silhouette=score,total=float(values[i]+2*score),terms=terms[i]))
    short.sort(key=lambda x:x['total']);old.save(OUT/'shortlist.json',short)
    refined=[]
    for rank,row in enumerate(short[:4]):
        p=samples[row['index']];u=np.clip((p-LOW.numpy())/(HIGH-LOW).numpy(),1e-4,1-1e-4);raw=torch.tensor(np.log(u/(1-u)),dtype=DT,requires_grad=True)
        opt=torch.optim.Adam([raw],lr=.04);history=[]
        for step in range(180):
            opt.zero_grad();decoded=LOW+(HIGH-LOW)*torch.sigmoid(raw);loss,t=objective.loss(decoded);loss.mean().backward();opt.step()
            if step in [0,89,179]:history.append(dict(step=step,loss=float(loss.detach()[0])));print('refine',rank,step,round(float(loss.detach()[0]),3),flush=True)
        final=(LOW+(HIGH-LOW)*torch.sigmoid(raw)).detach().numpy()
        with torch.no_grad():loss,t=objective.loss(torch.tensor(final))
        score,per=image_score(m,final,renderer,targets);total=float(loss[0])+2*score
        save_motion(m,final,f'refined_{rank}')
        refined.append(dict(rank=rank,seed=row['index'],parameters=final.tolist(),numeric=float(loss[0]),silhouette=score,total=total,history=history,terms={k:float(v[0])for k,v in t.items()}))
    # Keep unrefined shortlist eligible: refinement must not win merely by running later.
    candidates=[dict(kind='refined',id=x['rank'],params=x['parameters'],total=x['total'])for x in refined]+[dict(kind='search',id=x['index'],params=samples[x['index']].tolist(),total=x['total'])for x in short]
    best=min(candidates,key=lambda x:x['total']);save_motion(m,DEFAULT,'default');save_motion(m,np.array(best['params']),'candidate')
    old.save(OUT/'refinement.json',refined);old.save(OUT/'selection.json',best)
    with torch.no_grad():dloss,dterms=objective.loss(torch.tensor(DEFAULT))
    ds,_=image_score(m,DEFAULT,renderer,targets);old.save(OUT/'default-score.json',dict(numeric=float(dloss[0]),silhouette=ds,total=float(dloss[0])+2*ds))
    print('Selected',best['kind'],best['id'],'score',best['total'],flush=True)

if __name__=='__main__':prepare()if sys.argv[1]=='prepare'else run()
