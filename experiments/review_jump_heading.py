"""Source fidelity, full-surface support and before/after jump review."""
from pathlib import Path
import json,sys,subprocess
import numpy as np,cv2
from PIL import Image,ImageDraw
from salvage_jump_motion import ROOT,OUT,Jump,TAKEOFF,LAND
from salvage_head_structure import Renderer
OUT=ROOT/'experiments/out/salvage_jump_heading_fix'

def mask(rgb):
 hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);m=((hsv[:,:,1]>40)|(hsv[:,:,2]<105)).astype('uint8');m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
 n,labels,stats,_=cv2.connectedComponentsWithStats(m);m=(labels==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype('uint8');contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(m,contours,-1,1,cv2.FILLED);return m.astype(bool)
def audit():
 model=Jump();r=model.rig;dom=r.weights.argmax(1);coeff=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);rows=json.loads((OUT/'annotations.json').read_text())['labels']
 edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);valid=length>1e-5;edges=edges[valid];length=length[valid]
 rr=Renderer();rr.cam=model.cam;rr.labels[:]=1;targets={f:mask(cv2.cvtColor(cv2.imread(str(OUT/f'source_frames/{f:04d}.png')),cv2.COLOR_BGR2RGB))for f in [0,10,20,28,34,44,51,76,119,24,38,60,96]}
 report={}
 for name in ['default','candidate']:
  if not (OUT/(name+'.npz')).exists():continue
  z=np.load(OUT/(name+'.npz'));G=z['R'];P=z['position'];v=np.einsum('tjab,njb->tna',G,coeff)+np.einsum('nj,tja->tna',r.weights,P);np.savez_compressed(OUT/(name+'-mesh.npz'),verts=v,faces=r.faces,fps=24)
  uv=model.project(z['points']);errors=[dict(frame=x['frame'],point=x['point'],split=x['split'],error=float(np.linalg.norm(uv[x['frame'],model.m.point_names.index(x['point'])]-x['uv'])))for x in rows]
  metrics={'source':{s:dict(mean=float(np.mean([x['error']for x in errors if x['split']==s])),max=float(max(x['error']for x in errors if x['split']==s)))for s in ['fit','heldout']},'rows':errors,'mesh_penetration_max':float(max(0,r.verts_arm[:,2].min()-v[:,:,2].min())),'terminal_motion':float(abs(v[100:]-v[100]).max()),'max_vertex_acceleration':float(np.linalg.norm(np.diff(v,n=2,axis=0)*24**2,axis=-1).max()),'max_unreachable_ankle_target':float(z['unreachable'].max())}
  stance=np.r_[0:TAKEOFF+1,LAND:120];pairs=np.r_[0:TAKEOFF,LAND:119];air=np.arange(TAKEOFF+1,LAND)
  for side,bones in [('L',[3,4]),('R',[7,8])]:
   foot=v[:,np.isin(dom,bones)];height=foot[:,:,2].min(1)-r.verts_arm[:,2].min();speed=np.linalg.norm(np.diff(foot,axis=0)[...,:2]*24,axis=-1)
   metrics[side+'_foot']={'support_abs_height_mean':float(abs(height[stance]).mean()),'support_abs_height_max':float(abs(height[stance]).max()),'support_material_speed_mean':float(speed[pairs].mean()),'support_material_speed_max':float(speed[pairs].max()),'air_min_clearance':float(height[air].min()),'apex_clearance':float(height[34]),'penetration_max':float(max(0,-height.min()))}
  stretch=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/length
  for group,ids in [('arms',[13,14,15,19,20,21]),('legs',[1,2,3,4,5,6,7,8])]:
   use=np.isin(dom[edges],ids).any(1);metrics[group+'_stretch_p99']=float(np.percentile(stretch[:,use],99));metrics[group+'_stretch_max']=float(stretch[:,use].max())
  metrics['bone_length_error']=float(abs(np.linalg.norm(P[:,1:]-P[:,r.parents[1:]],axis=-1)-np.linalg.norm(r.heads[1:]-r.heads[r.parents[1:]],axis=-1)).max());metrics['wrist_relative_error']=float(abs(G[:,[14,20]].transpose(0,1,3,2)@G[:,[15,21]]-np.eye(3)).max());assert metrics['bone_length_error']<1e-8 and metrics['wrist_relative_error']<1e-8
  sil=[]
  for f,target in targets.items():
   pred=rr.render(v[f],False)>0;target=cv2.resize(target.astype('uint8'),(640,360),interpolation=cv2.INTER_NEAREST).astype(bool);sil.append(dict(frame=f,error=1-float((pred&target).sum()/max(1,(pred|target).sum()))))
  metrics['silhouette_mean']=float(np.mean([x['error']for x in sil]));metrics['silhouette_rows']=sil;report[name]=metrics
 (OUT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:{a:b for a,b in v.items()if a not in ['rows','silhouette_rows']}for k,v in report.items()},indent=2))
def package():
 writers={name:cv2.VideoWriter(str(OUT/(name+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),24,(1920,390))for name in ['comparison','orthogonal']};phases=[]
 for f in range(120):
  for view,name in [('side','comparison'),('orthogonal','orthogonal')]:
   sheet=Image.new('RGB',(1920,390),'white');d=ImageDraw.Draw(sheet)
   for i,(label,path)in enumerate([('New AI jump reference',OUT/f'source_frames/{f:04d}.png'),('Before: fitted jump',OUT/f'mesh_frames/default_{view}/{f:04d}.png'),('After: heading correction',OUT/f'mesh_frames/candidate_{view}/{f:04d}.png')]):
    sheet.paste(Image.open(path).resize((640,360)),(i*640,30));d.text((i*640+8,8),f'{label} | {f/24:.2f}s',fill='black')
   writers[name].write(cv2.cvtColor(np.array(sheet),cv2.COLOR_RGB2BGR))
   if view=='side'and f in [20,28,34,44,51,90]:phases.append(sheet.resize((1440,292)))
 for name,w in writers.items():
  w.release();subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/(name+'.avi')),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(OUT/(name+'.mp4'))],check=True)
 sheet=Image.new('RGB',(1440,292*len(phases)),'white')
 for i,im in enumerate(phases):sheet.paste(im,(0,i*292))
 sheet.save(OUT/'comparison-phases.jpg')
if __name__=='__main__':audit()if sys.argv[1]=='audit'else package()
