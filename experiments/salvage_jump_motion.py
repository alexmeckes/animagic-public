"""Jump-specific authored action and bounded source fit with planted ankle targets."""
from pathlib import Path
import sys,json
import numpy as np,torch
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import salvage_landmark_fall as old
from salvage_hand_followthrough import align
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
OUT=ROOT/'experiments/out/salvage_jump'
SPEC=[('heading',-8,8,0),('turn',70,105,90),('x',-.06,.06,0),('y',-.04,.08,.025),
 ('crouch',.025,.085,.06),('height',.045,.16,.105),('tuck',0,.04,.018),('torso',5,28,16),
 ('arm_back',15,60,40),('arm_up',45,100,75),('elbow',5,40,20),('landing',.015,.085,.045)]
LOW=np.array([s[1]for s in SPEC]);HIGH=np.array([s[2]for s in SPEC]);DEFAULT=np.array([s[3]for s in SPEC])
KNOTS=np.array([0,10,20,24,34,44,51,76,119]);TAKEOFF=24;LAND=44

def rot(axis,deg):return Rotation.from_euler(axis,np.asarray(deg).reshape(-1,1),degrees=True).as_matrix()
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def inputs():
 r=load_rig(old.RIG);d=json.loads(old.CAMERA.read_text())['cameras']['side_high'];d['lens_mm']=40
 return r,PinholeCamera.from_blender(d)
class Jump:
 def __init__(self):
  self.rig,self.cam=inputs();self.m=old.Model(self.rig,self.cam);self.h=self.rig.heads;self.coeff=self.m.coeff.numpy();self.weights=self.m.weights.numpy()
 def generate(self,params,times=np.arange(120)):
  p=dict(zip([s[0]for s in SPEC],params));t=np.asarray(times);T=len(t);curve=lambda y:PchipInterpolator(KNOTS,y)(t)
  q=np.clip((t-TAKEOFF)/(LAND-TAKEOFF),0,1);heading=p['heading']+p['turn']*smooth(q);yaw=rot('z',heading)
  squat=curve([0,.2,1,0,0,0,1,0,0]);rootz=curve([self.h[0,2],self.h[0,2]-.2*p['crouch'],self.h[0,2]-p['crouch'],self.h[0,2],self.h[0,2]+p['height'],self.h[0,2],self.h[0,2]-p['landing'],self.h[0,2],self.h[0,2]])
  lean=curve([0,p['torso']*.3,p['torso'],3,0,2,p['torso']*.8,0,0]);rootxy=np.einsum('tij,tj->ti',yaw,np.stack([np.zeros(T),.025*squat,np.zeros(T)],1))+np.array([p['x'],p['y'],0])
  root=rootxy.copy();root[:,2]=rootz
  globalR={0:yaw@rot('x',lean),9:yaw@rot('x',lean),10:yaw@rot('x',lean),11:yaw@rot('x',lean),16:yaw@rot('x',lean*.3),17:yaw@rot('x',lean*.1)}
  air=(t>TAKEOFF)&(t<LAND);rise=np.where(air,rootz-self.h[0,2]+p['tuck']*np.sin(np.pi*q),0)
  armswing=curve([0,p['arm_back']*.8,p['arm_back'],0,-p['arm_up'],-p['arm_up']*.45,5,0,0]);bend=curve([12,10,10,p['elbow'],p['elbow'],p['elbow']*.6,12,12,12])
  for side,j in [(1,13),(-1,19)]:
   globalR[j]=yaw@rot('x',armswing)@rot('y',np.full(T,side*70))
   globalR[j+1]=yaw@rot('x',armswing-bend)@rot('y',np.full(T,side*70));globalR[j+2]=globalR[j+1]
  G=[];P=[];reach=[]
  for j,parent in enumerate(self.rig.parents):
   pos=root if parent<0 else P[parent]+np.einsum('tij,j->ti',G[parent],self.h[j]-self.h[parent])
   if j in [1,5]:
    foot=j+2;xy=self.h[foot]-self.h[0];xy[2]=0
    target=np.einsum('tij,j->ti',yaw,xy)+np.array([p['x'],p['y'],self.h[foot,2]]);target[:,2]+=rise
    upper=self.h[j+1]-self.h[j];lower=self.h[j+2]-self.h[j+1];a=np.linalg.norm(upper);b=np.linalg.norm(lower)
    axis=target-pos;dist=np.linalg.norm(axis,axis=-1);axis/=dist[:,None];d=np.clip(dist,abs(a-b)+1e-6,a+b-1e-6);reach.append(np.maximum(0,dist-(a+b)))
    along=(a*a-b*b+d*d)/(2*d);height=np.sqrt(np.maximum(1e-12,a*a-along*along));pole=np.einsum('tij,j->ti',yaw,[0,-1,0]);pole-=axis*np.sum(pole*axis,axis=-1)[:,None];pole/=np.linalg.norm(pole,axis=-1)[:,None]
    knee=pos+axis*along[:,None]+pole*height[:,None];ankle=pos+axis*d[:,None]
    # Preserve actor heading (including twist around nearly vertical legs).
    # Aligning from world rest alone gives correct joint heads but a twisted skin.
    globalR[j]=np.stack([align(yaw[i]@upper,knee[i]-pos[i])@yaw[i]for i in range(T)])
    globalR[j+1]=np.stack([align(yaw[i]@lower,ankle[i]-knee[i])@yaw[i]for i in range(T)])
    globalR[foot]=yaw;globalR[foot+1]=yaw
   G.append(globalR[j]if j in globalR else G[parent]);P.append(pos)
  G=np.stack(G,1);P=np.stack(P,1);local=np.stack([G[:,j]if par<0 else G[:,par].transpose(0,2,1)@G[:,j]for j,par in enumerate(self.rig.parents)],1)
  anchors=np.einsum('tjab,njb->tna',G,self.coeff)+np.einsum('nj,tja->tna',self.weights,P)
  return dict(R=G,position=P,local=local,points=np.concatenate([P,anchors],1),fps=24,parameters=params,unreachable=np.stack(reach,-1))
 def save(self,p,name):np.savez_compressed(OUT/(name+'.npz'),**self.generate(p))
 def project(self,x):
  camera=x@self.cam.R_wc.T+self.cam.t_wc;depth=-camera[...,2]
  return np.stack([self.cam.cx+self.cam.f_px*camera[...,0]/depth,self.cam.cy-self.cam.f_px*camera[...,1]/depth],-1)

def prepare():
 assert not (OUT/'default.npz').exists();m=Jump();m.save(DEFAULT,'default')
 old.save(OUT/'motion-protocol.json',dict(date='2026-09-13',path='Video-conditioned authored jump, original Salvage SkinTokens rig',hypothesis='Jump phase prior with fixed stance ankle targets preserves support during video fitting; neutral wrists follow forearms.',budget='One authored seed, source review, one bounded least-squares fit(max120 evaluations); no search sweep or shared default promotion.',parameters=SPEC,phases=KNOTS.tolist(),takeoff=TAKEOFF,landing=LAND,turn='Video adds a quarter-turn. Approximate actor yaw changes only in flight; camera assumed fixed.',priors='Bilateral ankle IK, no ankle pitch during stance, paired arm swing, neutral wrists, phase timing and hidden depth. Not a dynamics simulation.',unknown='AI source shape drift, actor/camera rotation ambiguity, exact contact times, original binding quality.',hashes={str(p.relative_to(ROOT)):old.digest(p)for p in [Path(__file__),old.RIG,old.GLB,old.CAMERA,OUT/'reference.mp4',OUT/'default.npz']}))
def fit():
 assert json.loads((OUT/'seed-review.json').read_text())['fit_allowed'];assert not (OUT/'candidate.npz').exists()
 protocol=json.loads((OUT/'motion-protocol.json').read_text())
 for p,h in protocol['hashes'].items():assert old.digest(ROOT/p)==h,p
 rows=[x for x in json.loads((OUT/'annotations.json').read_text())['labels']if x['split']=='fit'];m=Jump();times=sorted(set(x['frame']for x in rows));fi=[times.index(x['frame'])for x in rows];ji=[m.m.point_names.index(x['point'])for x in rows];target=np.array([x['uv']for x in rows]);sigma=np.array([x['sigma_px']for x in rows])
 def residual(p):
  z=m.generate(p,times);uv=m.project(z['points'])[fi,ji];return np.r_[((uv-target)/sigma[:,None]).ravel(),.5*(p-DEFAULT)/(HIGH-LOW),z['unreachable'].ravel()/.005]
 result=least_squares(residual,DEFAULT,bounds=(LOW,HIGH),max_nfev=120,loss='soft_l1',f_scale=1,x_scale=HIGH-LOW,diff_step=1e-4)
 m.save(result.x,'candidate');old.save(OUT/'fit.json',dict(parameters=result.x.tolist(),nfev=result.nfev,cost=result.cost,success=bool(result.success),message=result.message,annotation_sha256=old.digest(OUT/'annotations.json')))
if __name__=='__main__':prepare()if sys.argv[1]=='prepare'else fit()
