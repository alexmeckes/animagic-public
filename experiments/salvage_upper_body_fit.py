"""One coupled upper-body fit with soft facing and saved hand-surface anchors."""
from pathlib import Path
import sys,json,time
import numpy as np,torch,cv2
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from experiments import salvage_neck_placement as neck
from experiments import salvage_facing_features as face
from experiments.salvage_h3_region_fit import old,DT,components
from animagic.stages.ik import axis_angle_to_matrix
OUT=ROOT/'experiments/out/salvage_upper_body_fit'
BASE=neck.OUT/'placement.npz'
FACING=ROOT/'experiments/out/salvage_head_structure/structure.npz'
ACTIVE=[9,10,11,12,13,14,15,16,18,19,20,21]
FRAMES=neck.FRAMES

class FitModel(old.Model):
    def __init__(self,r,c):
        super().__init__(r,c);dom=r.weights.argmax(1)
        ids=np.flatnonzero(dom==17);hands=np.flatnonzero(np.isin(dom,[15,21]))
        coeff=r.weights[:,:,None]*(r.verts_arm[:,None,:]-r.heads[None,:,:])
        self.hc=torch.tensor(coeff[ids]);self.hw=torch.tensor(r.weights[ids])
        self.ac=torch.tensor(coeff[hands]);self.aw=torch.tensor(r.weights[hands]);self.hand_ids=hands
        self.hand_sides=[torch.tensor(np.flatnonzero(dom[hands]==j))for j in [15,21]]


def solve(m,z,head_ref,targets,B,frames,rows,tag,hand_truth=None,steps=400):
    local=torch.tensor(z['local']);root=torch.tensor(z['position'][:,0]);G0=torch.tensor(z['R']);P0=torch.tensor(z['position'])
    ref=torch.tensor(head_ref);B=torch.tensor(B);T=len(local)
    raw=torch.zeros((B.shape[1],len(ACTIVE),3),dtype=DT,requires_grad=True)
    hr=torch.zeros((B.shape[1],3),dtype=DT,requires_grad=True)
    radii=torch.tensor([.8 if j in [9,10,11,12,18]else 1. if j==16 else 1.2 for j in ACTIVE],dtype=DT)[None,:,None]
    fi=torch.tensor(sorted(targets));target=torch.tensor(np.array([targets[f]for f in sorted(targets)]),dtype=DT)
    with torch.no_grad():
        hand0=m.skin(G0,P0,m.ac,m.aw)if hand_truth is None else torch.tensor(hand_truth)
        sample0=m.skin(G0,P0,m.sample_coeff,m.sample_weights)
        floor=float(m.rig.verts_arm[:,2].min());prior_floor=torch.relu(floor-sample0[...,2]).max(-1).values
        hand_floor=torch.stack([torch.relu(floor-hand0[:,ids,2]).max(-1).values for ids in m.hand_sides],-1)
    anchor_weight=torch.tensor([5. if 50<=f<=61 else 1. for f in frames],dtype=DT)
    if rows:
        label_f=torch.tensor([r['frame']-frames[0]for r in rows]);label_j=torch.tensor([m.point_names.index(r['point'])for r in rows])
        uv=torch.tensor([r['uv']for r in rows],dtype=DT);sigma=torch.tensor([r['sigma_px']for r in rows],dtype=DT)
    def evaluate():
        knots=radii*raw/torch.sqrt(1+raw.square().sum(-1,keepdim=True));delta=torch.einsum('tk,kja->tja',B,knots)
        hk=.8*hr/torch.sqrt(1+hr.square().sum(-1,keepdim=True));hd=B@hk
        rot=axis_angle_to_matrix(delta);head_global=axis_angle_to_matrix(hd)@ref
        G=[];P=[];changed=[]
        for j,p in enumerate(m.rig.parents):
            lj=rot[:,ACTIVE.index(j)]@local[:,j]if j in ACTIVE else local[:,j]
            if j==17:lj=G[p].transpose(-1,-2)@head_global
            changed.append(lj)
            G.append(lj if p<0 else G[p]@lj)
            P.append(root if p<0 else P[p]+(G[p]@(m.heads[j]-m.heads[p])[:,None])[...,0])
        G=torch.stack(G,1);P=torch.stack(P,1)
        return torch.stack(changed,1),G,P,delta,hd
    opt=torch.optim.Adam([raw,hr],lr=.018);history=[];start=time.monotonic()
    for i in range(steps):
        opt.zero_grad();changed,G,P,delta,hd=evaluate()
        head=m.skin(G[fi],P[fi],m.hc,m.hw);box=neck.bounds(m.project(head))
        center=((box[:,:2]-target[:,:2])/20).square().mean();extent=((box[:,2:]-target[:,2:])/30).square().mean()
        hands=m.skin(G,P,m.ac,m.aw)
        anchor=(((hands-hand0)/.008).square().mean((1,2))*anchor_weight).mean()
        samples=m.skin(G,P,m.sample_coeff,m.sample_weights)
        floor_loss=(torch.relu(torch.relu(floor-samples[...,2]).max(-1).values-prior_floor-.001)/.005).square().mean()
        hp=torch.stack([torch.relu(floor-hands[:,ids,2]).max(-1).values for ids in m.hand_sides],-1)
        contact=(torch.relu(hp-hand_floor-.0005)/.003).square().mean()
        facing=(hd/.5).square().mean();prior=delta.square().mean()
        smooth=(torch.diff(P-P0,n=2,dim=0)*24**2/10).square().mean()if T>2 else torch.tensor(0.)
        angular=(torch.diff(delta,n=2,dim=0)*24**2/100).square().mean()if T>2 else torch.tensor(0.)
        loss=center+.25*extent+4*anchor+2*contact+floor_loss+.2*facing+.08*prior+.15*smooth+.1*angular
        terms=dict(center=center,extent=extent,hand_anchor=anchor,contact=contact,floor=floor_loss,facing=facing)
        if rows:
            points=torch.cat([P,m.skin(G,P,m.coeff,m.weights)],1)
            labels=(torch.sqrt(1+((m.project(points)[label_f,label_j]-uv)/sigma[:,None]).square())-1).mean()
            loss+=.5*labels;terms['source_labels']=labels
        assert torch.isfinite(loss);loss.backward();opt.step()
        if i in [0,steps//2-1,steps-1]:
            row=dict(step=i,loss=float(loss.detach()),terms={k:float(v.detach())for k,v in terms.items()});history.append(row);print(tag,row,flush=True)
    with torch.no_grad():changed,G,P,delta,hd=evaluate();_,_,pts,_=m.evaluate(changed,root)
    result=dict(local=changed.numpy(),R=G.numpy(),position=P.numpy(),points=pts.numpy(),fps=24,delta=delta.numpy(),head_delta=hd.numpy())
    old.save(OUT/(tag+'-optimization.json'),dict(history=history,seconds=time.monotonic()-start))
    np.savez_compressed(OUT/(tag+'.npz'),**result)
    return result


def prepare():
    OUT.mkdir(exist_ok=False)
    paths=[Path(__file__),Path(old.__file__),Path(neck.__file__),Path(face.__file__),BASE,FACING,old.GLB,old.RIG,old.CAMERA,old.SOURCE,old.OUT/'annotations.json']
    paths += [face.OUT/f'source-{f:03d}.png'for f in FRAMES]
    old.save(OUT/'protocol.json',dict(hashes={str(p.relative_to(ROOT)):old.digest(p)for p in paths},
        hypothesis='Freeing spine/neck and compensating through arms can recover head placement while keeping saved hand surfaces stable, with head facing treated as uncertain.',
        path='Experimental Salvage one-shot video reconstruction; saved SkinTokens rig, source, neck-fit candidate and facing estimate reused.',
        budget='One280-step known-observation coupled recovery control then one400-step fit. No sweep. Local CPU and Blender only, no new fal/GPU inference.',
        motion='Active joints9..21 except17 controlled separately. Torso/clavicle corrections bounded.8rad, neck1rad, arms1.2rad; global head correction bounded.8rad around saved facing estimate, soft prior width.5rad. Root/hip/legs, bone lengths and skin fixed.',
        timing='Only39..67 changes. Five smoothstep knots45,49,53,57,64 with zero corrections38,68. New delta curves relative to saved neck-fit motion.',
        evidence='Source head bbox center/extent45,49,53,57,64. Original fit upper-limb joint labels in interval, excluding crown/nose extrema. Heldout8,38,60,105 coordinates excluded.',
        priors='Saved per-vertex hand trajectories preserved within soft8mm scale,5x strength during50..61 support. These trajectories and support timing are inferred preservation targets, not verified 3D source contacts. Facing, fixed camera, anatomy and smoothness are priors.',
        loss='head center1(/20px),extent.25(/30px),hand-surface anchor4(/.008rig units),hand-floor excess2(/.003),body-floor excess1(/.005),facing.2(/.5rad),pose.08,joint accel.15,angular accel.1,source labels.5.',
        floor='Penalize worst-per-hand excess over baseline penetration plus.0005 and sampled full-body excess over baseline plus.001. Full-mesh extrema independently reviewed.',
        evaluation='Original labels and raw head placement, normalized head structure, per-hand maximum surface drift and penetration, leg/root preservation, bone lengths, head-facing departure, full mesh strain/acceleration and independent view. Reject material contact regressions.',
        limitations='Single manually observed source, no camera recovery, unknown far anatomy, preserved hands may already be wrong. No skin optimization, bone scaling, export, engine qualification or default promotion.'))


def run():
    for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert old.digest(ROOT/p)==h,p
    assert not (OUT/'coupled.npz').exists();torch.set_num_threads(2)
    r,c,_,_=old.read_inputs();m=FitModel(r,c);z=np.load(BASE);facing=np.load(FACING)
    # Known observation control: torso perturbation with target head and hands
    # from the actual mesh. This is local recovery, not 3D uniqueness.
    truth={k:z[k][53:54].copy()for k in ['local','R','position','points']}
    local=truth['local'].copy()
    for j,rv in [(9,[.08,-.06,.04]),(10,[.08,.04,-.05]),(13,[.12,-.07,.03]),(19,[-.1,.08,.02])]:local[:,j]=Rotation.from_rotvec(rv).as_matrix()@local[:,j]
    with torch.no_grad():
        G,P,pts,_=m.evaluate(torch.tensor(local),torch.tensor(truth['position'][:,0]));head=m.skin(torch.tensor(truth['R']),torch.tensor(truth['position']),m.hc,m.hw)
        target=neck.bounds(m.project(head))[0].numpy();hand_truth=m.skin(torch.tensor(truth['R']),torch.tensor(truth['position']),m.ac,m.aw).numpy()
        initial_hand=m.skin(G,P,m.ac,m.aw).numpy()
    seed=dict(local=local,R=G.numpy(),position=P.numpy(),points=pts.numpy())
    control=solve(m,seed,truth['R'][:,17],{0:target},np.ones((1,1)),[53],[],'control',hand_truth,280)
    with torch.no_grad():
        cv=m.skin(torch.tensor(control['R']),torch.tensor(control['position']),m.ac,m.aw).numpy()
        hv=m.skin(torch.tensor(control['R']),torch.tensor(control['position']),m.hc,m.hw)
    result=dict(initial_hand_mean_error=float(np.linalg.norm(initial_hand-hand_truth,axis=-1).mean()),final_hand_mean_error=float(np.linalg.norm(cv-hand_truth,axis=-1).mean()),
                final_head_center_error=float(np.linalg.norm(neck.bounds(m.project(hv))[0,:2].numpy()-target[:2])),
                final_head_orientation_error_deg=float(Rotation.from_matrix(control['R'][0,17]@truth['R'][0,17].T).magnitude()*180/np.pi))
    old.save(OUT/'controls.json',result);print(result,flush=True)
    assert result['final_hand_mean_error']<.005 and result['final_head_center_error']<8 and result['final_head_orientation_error_deg']<10,'Coupled recovery failed; stop before real fit'
    targets={}
    for f in FRAMES:
        rgb=cv2.cvtColor(cv2.imread(str(face.OUT/f'source-{f:03d}.png')),cv2.COLOR_BGR2RGB);_,masks=components(rgb,'head');y,x=np.where(masks[0]);targets[f-39]=[float(v)for v in [(x.min()+x.max())/2,(y.min()+y.max())/2,x.max()-x.min(),y.max()-y.min()]]
    rows=[a for a in json.loads((old.OUT/'annotations.json').read_text())['labels']if a['split']=='fit'and 39<=a['frame']<=67 and a['point']not in ['crown','nose']]
    seed={k:z[k][39:68].copy()for k in ['local','R','position','points']}
    result=solve(m,seed,facing['R'][39:68,17],targets,face.basis()[39:68],list(range(39,68)),rows,'active')
    local=z['local'].copy();local[39:68]=result['local']
    with torch.no_grad():G,P,pts,_=m.evaluate(torch.tensor(local),torch.tensor(z['position'][:,0]))
    env=np.zeros(120);env[39:68]=1
    np.savez_compressed(OUT/'coupled.npz',local=local,R=G.numpy(),position=P.numpy(),points=pts.numpy(),fps=24,envelope=env)

if __name__=='__main__':prepare()if sys.argv[1]=='prepare'else run()
