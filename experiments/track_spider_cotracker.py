"""One bounded cropped CoTracker trial against frozen assisted spider landmarks."""
from pathlib import Path
import sys,json,hashlib,time,subprocess,os
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
P=R/'experiments/out/spider_walk_v2';O=P/'video-guided';D=O/'cotracker';ANCH=O/'observations-probe.npz'
CKPT=Path.home()/'.cache/torch/hub/checkpoints/scaled_offline.pth';REPO=CKPT.parent.parent/'facebookresearch_co-tracker_main'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def prepare():
 D.mkdir(exist_ok=False);a=np.load(ANCH)
 # New manual audit coordinates, chosen before candidate inference. No evaluation seeds.
 old=json.loads((O/'nonanchor-foot-audit.json').read_text())
 frames=[10,16,23,28];xy=[[[572,755],[452,807],[415,616],[552,280],[838,930],[994,733],[1056,770],[1044,367]],old['source_xy_1440'][0],old['source_xy_1440'][1],[[535,1028],[445,813],[409,651],[522,596],[852,985],[949,1023],[1070,785],[992,701]]]
 valid=np.ones((4,8),bool);valid[1,7]=False;valid[3,7]=False
 dump(D/'evaluation-labels.json',dict(frames=frames,xy=xy,valid=valid.tolist(),reviewer='Codex agent',coordinate_size=[1440,1440],uncertainty_pixels=20,limits=['Visible surface tips approximate terminal joint positions.','Frames16/23 reuse a prior audit; frames10/28 freshly marked before inference.','All four evaluation frames are withheld from query anchors; source images remain part of tracker input.','One source clip only; not generalization.']))
 cap=cv2.VideoCapture(str(P/'source.mp4'));bounds=[]
 while True:
  ok,im=cap.read()
  if not ok:break
  b,g,r=[im[:,:,i].astype(float) for i in range(3)];mask=((r>1.3*g)&(b>1.2*g)&(b>.45*r)&(r>45)&(g<110))|((r>1.3*g)&(g>1.4*b)&(r>130)&(g>65));ys,xs=np.nonzero(mask);bounds.append([xs.min(),ys.min(),xs.max(),ys.max()])
 cap.release();bounds=np.array(bounds);size=np.ceil((bounds[:,2:]-bounds[:,:2]).max(0)+100).astype(int);size+=size%2;origins=np.clip(np.rint((bounds[:,:2]+bounds[:,2:]-size)/2),0,1440-size).astype(int);np.savez(D/'crop.npz',origins=origins,size=size)
 pixels=[];times=[];markers=[];anchors=[]
 for i,f in enumerate(a['frames']):
  for j in range(24):
   if a['weights'][i,j]>0:pixels.append(a['xy'][i,j]);times.append(f*4);markers.append(j);anchors.append(i)
 np.savez(D/'queries.npz',pixels=pixels,t=times,marker=markers,anchor=anchors)
 protocol=dict(hypothesis='Cropped joint CoTracker3 tracking improves distal coverage and accuracy over anchored LK without changing the rig or solver.',services='One local Apple MPS CoTracker3 offline inference; no remote GPU, generation, rigging, or ActionMesh run.',budget='One tracker configuration, timeout600s; refit once only if tracking gates and visual identity review pass.',anchors=a['frames'].tolist(),evaluation_frames=frames,crop_size=size.tolist(),queries=len(pixels),tracking=dict(native_fps=24,backward=True,agreement_pixels=12,visibility_threshold=.5,chain_max_projected_length_margin_pixels=20),gates=dict(foot_coverage_min=.65,coverage_gain_min=.15,accepted_median_max_pixels=20,accepted_p95_max_pixels=40,common_median_regression_max_pixels=5,common_p95_regression_max_pixels=10),limits=['Assisted query initialization retained.','Predicted visibility and anchor agreement do not prove anatomical identity.','Hidden points remain unknown; fixed camera and projected-length check are approximations.'],hashes={str(p):sha(p) for p in [P/'source.mp4',ANCH,O/'observations-full.npz',D/'evaluation-labels.json',D/'queries.npz',D/'crop.npz',CKPT,REPO/'cotracker/predictor.py',R/'animagic/remote/runpod_track.py',Path(__file__)]})
 dump(D/'protocol.json',protocol);print(json.dumps({k:protocol[k] for k in ['crop_size','queries','gates']}),flush=True)
def run():
 assert not (D/'tracks.npz').exists()
 env=dict(os.environ,COTRACKER_CKPT=str(CKPT),PYTORCH_ENABLE_MPS_FALLBACK='1');env['PYTHONPATH']=str(REPO)+os.pathsep+env.get('PYTHONPATH','');start=time.monotonic()
 cmd=[sys.executable,str(R/'animagic/remote/runpod_track.py'),'--video',str(P/'source.mp4'),'--queries',str(D/'queries.npz'),'--out',str(D/'tracks.npz'),'--crop',str(D/'crop.npz'),'--max-width','1440','--device','mps','--backward']
 with (D/'tracking.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
 dump(D/'execution.json',dict(seconds=time.monotonic()-start,command=cmd,tracks_sha256=sha(D/'tracks.npz')))
def analyze():
 from animagic.rig import load_rig
 a=np.load(ANCH);q=np.load(D/'queries.npz');z=np.load(D/'tracks.npz');tr=z['tracks'];vis=z['visibility']>.5;F=tr.shape[0];xy=np.zeros((F,24,2));weight=np.zeros((F,24));agreement=np.full((F,24),np.nan)
 lookup={(int(i),int(j)):k for k,(i,j) in enumerate(zip(q['anchor'],q['marker']))}
 for i in range(len(a['frames'])-1):
  start,end=(a['frames'][i:i+2]*4).astype(int);sl=slice(start,end+1);t=np.linspace(0,1,end-start+1)[:,None]
  for j in range(24):
   k=lookup.get((i,j));l=lookup.get((i+1,j))
   if k is None or l is None:continue
   d=np.linalg.norm(tr[sl,k]-tr[sl,l],axis=-1);xy[sl,j]=(1-t)*tr[sl,k]+t*tr[sl,l];weight[sl,j]=(vis[sl,k]&vis[sl,l]&(d<12))*min(a['weights'][i,j],a['weights'][i+1,j]);agreement[sl,j]=d
 # A 2D segment cannot exceed its fixed 3D bone length under this orthographic camera,
 # allowing a 20px margin for source mismatch/annotation. Reject rather than relabel.
 r=load_rig(P/'skintokens/calibrated/reimported-rig.npz');scale=np.linalg.norm(a['A'][0]);chain_rejections=0
 for leg in range(8):
  for x,y in [(leg*3,leg*3+1),(leg*3+1,leg*3+2)]:
   maxlen=np.linalg.norm(r.heads[a['joints'][x]]-r.heads[a['joints'][y]])*scale+20
   bad=(weight[:,x]>0)&(weight[:,y]>0)&(np.linalg.norm(xy[:,x]-xy[:,y],axis=-1)>maxlen);chain_rejections+=int(bad.sum());weight[bad,x]=0;weight[bad,y]=0
 for i,f in enumerate(a['frames']):xy[f*4]=a['xy'][i];weight[f*4]=a['weights'][i];agreement[f*4]=0
 np.savez_compressed(D/'observations.npz',xy=xy[::4],weights=weight[::4],frames=np.arange(31),joints=a['joints'],names=a['names'],kinds=a['kinds'],A=a['A'],offset=a['offset'],track_disagreement=agreement[::4])
 labels=json.loads((D/'evaluation-labels.json').read_text());fr=np.array(labels['frames']);truth=np.array(labels['xy']);valid=np.array(labels['valid']);feet=np.arange(2,24,3);old=np.load(O/'observations-full.npz');newxy=xy[fr*4][:,feet];oldxy=old['xy'][fr][:,feet];nv=(weight[fr*4][:,feet]>0)&valid;ov=(old['weights'][fr][:,feet]>0)&valid;common=nv&ov;err=np.linalg.norm(newxy-truth,axis=-1);olderr=np.linalg.norm(oldxy-truth,axis=-1)
 def stats(e,v):return dict(count=int(v.sum()),median_pixels=float(np.median(e[v])) if v.any() else None,p95_pixels=float(np.quantile(e[v],.95)) if v.any() else None)
 new=stats(err,nv);prev=stats(olderr,ov);ns=stats(err,common);ps=stats(olderr,common);coverage=float(nv.sum()/valid.sum());oldcoverage=float(ov.sum()/valid.sum());gates=dict(coverage=coverage>=.65 and coverage-oldcoverage>=.15,accuracy=new['median_pixels'] is not None and new['median_pixels']<=20 and new['p95_pixels']<=40,common=bool(common.any()) and ns['median_pixels']<=ps['median_pixels']+5 and ns['p95_pixels']<=ps['p95_pixels']+10)
 report=dict(evaluation_frames=fr.tolist(),evaluation_visible_count=int(valid.sum()),candidate=new,baseline_lk=prev,candidate_coverage=coverage,baseline_coverage=oldcoverage,candidate_common=ns,baseline_common=ps,candidate_errors=err.tolist(),baseline_errors=olderr.tolist(),candidate_valid=nv.tolist(),baseline_valid=ov.tolist(),valid_markers_per_frame=(weight[::4]>0).sum(1).tolist(),valid_feet_per_frame=(weight[::4][:,feet]>0).sum(1).tolist(),projected_chain_rejections=chain_rejections,gates=gates,numeric_tracking_passed=all(gates.values()),visual_identity_review='pending',hashes={str(p):sha(p) for p in [D/'tracks.npz',D/'observations.npz',D/'evaluation-labels.json']});dump(D/'tracking-evaluation.json',report)
 font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
 for i,f in enumerate(fr):
  canvas=Image.new('RGB',(1440,760),'#17202b');draw=ImageDraw.Draw(canvas)
  for col,(name,coords,good) in enumerate([('BASELINE / LK',oldxy,ov),('CANDIDATE / CoTracker3',newxy,nv)]):
   im=Image.open(P/f'source-frames/{f:04d}.png').convert('RGB').resize((720,720));d=ImageDraw.Draw(im)
   for j in range(8):
    if not valid[i,j]:continue
    x,y=truth[i,j]*.5;d.ellipse((x-5,y-5,x+5,y+5),outline='lime',width=2);xx,yy=coords[i,j]*.5
    if good[i,j]:d.line([(x,y),(xx,yy)],fill='red',width=2);d.ellipse((xx-3,yy-3,xx+3,yy+3),fill='cyan');d.text((xx+4,yy),str(j),fill='black',font=font)
   canvas.paste(im,(col*720,40));draw.text((col*720+12,10),f'{name} / {f/6:.2f}s / green: audit, cyan: accepted track',fill='white',font=font)
  canvas.save(D/f'audit-{f:02d}.jpg')
 print(json.dumps({k:report[k] for k in ['candidate','baseline_lk','candidate_coverage','baseline_coverage','candidate_common','baseline_common','gates','projected_chain_rejections']}),flush=True)
if __name__=='__main__':{'prepare':prepare,'run':run,'analyze':analyze}[sys.argv[1]]()
