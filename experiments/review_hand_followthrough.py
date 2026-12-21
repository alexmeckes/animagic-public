"""Frozen-body and hand surface audit plus fixed-view comparison."""
import json,sys,subprocess
from pathlib import Path
import numpy as np,torch,cv2
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
from salvage_hand_followthrough import ROOT,OUT,BASE,old

def audit():
 r,c,_,_=old.read_inputs();m=old.Model(r,c);d=r.weights.argmax(1);coeff=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0)
 length=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);valid=length>1e-5;edges=edges[valid];length=length[valid]
 rows=json.loads((old.OUT/'annotations.json').read_text())['labels'];report={};meshes={}
 for name,path in [('baseline',BASE),('candidate',OUT/'candidate.npz')]:
  z=np.load(path);G=z['R'];P=z['position'];v=np.einsum('tjab,njb->tna',G,coeff)+np.einsum('nj,tja->tna',r.weights,P);meshes[name]=v
  np.savez_compressed(OUT/(name+'-mesh.npz'),verts=v,faces=r.faces,fps=24)
  uv=m.project(torch.tensor(z['points'])).numpy();errors=[dict(frame=x['frame'],point=x['point'],split=x['split'],error=float(np.linalg.norm(uv[x['frame'],m.point_names.index(x['point'])]-x['uv'])))for x in rows]
  metric={'source_errors':{split:{'mean':float(np.mean([x['error']for x in errors if x['split']==split])),'max':float(max(x['error']for x in errors if x['split']==split))}for split in ['fit','heldout']},'rows':errors,'full_mesh_penetration_max':float(max(0,r.verts_arm[:,2].min()-v[:,:,2].min()))}
  stretch=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/length
  arms=np.isin(d[edges],[13,14,15,19,20,21]).any(1);metric['arm_stretch_p99']=float(np.percentile(stretch[:,arms],99));metric['arm_stretch_max']=float(stretch[:,arms].max())
  for j in [15,21]:
   hand=v[:,d==j];ang=np.linalg.norm(Rotation.from_matrix(G[1:,j]@G[:-1,j].transpose(0,2,1)).as_rotvec(),axis=-1)*180/np.pi
   metric[r.bone_names[j]]={'peak_orientation_step_deg':float(ang.max()),'peak_orientation_step_frame':int(ang.argmax()+1),'peak_material_speed':float(np.linalg.norm(np.diff(hand,axis=0)*24,axis=-1).max()),'peak_vertex_acceleration':float(np.linalg.norm(np.diff(hand,n=2,axis=0)*24**2,axis=-1).max()),'penetration_max':float(max(0,r.verts_arm[:,2].min()-hand[:,:,2].min()))}
  report[name]=metric
 protected=r.weights[:,[13,14,15,19,20,21]].sum(-1)==0
 report['preservation']={'support49_onward_mesh_max_change':float(abs(meshes['candidate'][49:]-meshes['baseline'][49:]).max()),'unaffected_vertices_max_change':float(abs(meshes['candidate'][:,protected]-meshes['baseline'][:,protected]).max()),'scope':'Exact surface preservation during all support/end frames; no finger articulation added.'}
 assert report['preservation']['support49_onward_mesh_max_change']==0 and report['preservation']['unaffected_vertices_max_change']==0
 (OUT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items()if k=='preservation'},indent=2))
def package():
 for view in ['side','orthogonal']:
  writer=cv2.VideoWriter(str(OUT/(view+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),24,(1280,390));phases=[]
  for f in range(120):
   canvas=Image.new('RGB',(1280,390),'white');draw=ImageDraw.Draw(canvas)
   for i,(label,path) in enumerate([('Before: authored fall',ROOT/f'experiments/out/salvage_collapse_fall/mesh_frames/default_{view}/{f:04d}.png'),('Wrist follow-through',OUT/f'mesh_frames/candidate_{view}/{f:04d}.png')]):
    canvas.paste(Image.open(path),(i*640,30));draw.text((i*640+8,8),f'{label} | frame {f}',fill='black')
   writer.write(cv2.cvtColor(np.array(canvas),cv2.COLOR_RGB2BGR))
   if f in [24,30,38,43,48,53]:phases.append(canvas)
  writer.release();subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/(view+'.avi')),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(OUT/(view+'.mp4'))],check=True)
  sheet=Image.new('RGB',(1280,390*len(phases)),'white')
  for i,im in enumerate(phases):sheet.paste(im,(0,i*390))
  sheet.save(OUT/(view+'-phases.jpg'))
if __name__=='__main__':audit()if sys.argv[1]=='audit'else package()
