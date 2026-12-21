from pathlib import Path
import json,io,hashlib
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
from animagic.rig import load_rig
from animagic.stages.contact_cleanup import fk
from animagic.stages.cleanup import motion_vertices
from animagic.stages.rig_quality import pose_sheet
from experiments.preserve_salvage_mesh import read
root=Path('experiments/out/salvage_direct_run');base=root/'anatomical';r=load_rig(base/'rig_data.npz');original=load_rig('runs/salvage-pear/rig/rig_data.npz');ix={n:i for i,n in enumerate(r.bone_names)}
poses=[];names=[]
for name,left,right,bendL,bendR in [('neutral',0,0,0,0),('arms_down',65,-65,0,0),('left_elbow',65,-65,-90,0),('right_elbow',65,-65,0,90),('both_elbows',65,-65,-90,90),('deep_knees',0,0,0,0)]:
 a=np.zeros((r.n_bones,3));a[ix['L_Upperarm'],1]=np.deg2rad(left);a[ix['R_Upperarm'],1]=np.deg2rad(right);a[ix['L_Forearm'],2]=np.deg2rad(bendL);a[ix['R_Forearm'],2]=np.deg2rad(bendR)
 if name=='deep_knees':
  for s in 'LR':
   for b,d in [('Thigh',-45),('Calf',90),('Foot',-45)]:a[ix[s+'_'+b],0]=np.deg2rad(d)
 poses.append(a);names.append(name)
R,t=fk(r,np.stack(poses),np.zeros((len(poses),3)));verts=motion_vertices(r,R,t)
pose_sheet(r,dict(verts=verts,names=names,front=np.array([0.,-1,0])),root/'articulation_sheet.png')
np.savez_compressed(root/'articulation.npz',R=R,t=t,verts=verts,pose_names=np.array(names))
def images(path):
 doc,buf=read(path);result=[]
 for im in doc.get('images',[]):
  view=doc['bufferViews'][im['bufferView']];offset=view.get('byteOffset',0);payload=buf[offset:offset+view['byteLength']];pic=Image.open(io.BytesIO(payload)).convert('RGBA');result.append({'size':pic.size,'pixel_sha256':hashlib.sha256(pic.tobytes()).hexdigest()})
 return result
surface={'original_vertices':len(original.verts_world),'new_vertices':len(r.verts_world),'original_triangles':len(original.faces),'new_triangles':len(r.faces),'nearest_surface_max_distance':float(max(cKDTree(original.verts_world).query(r.verts_world)[0].max(),cKDTree(r.verts_world).query(original.verts_world)[0].max())),'original_texture_pixels':images('runs/salvage-pear/rig/rigged.glb'),'new_texture_pixels':images(base/'run/retained_mesh/animated.glb'),'scope':'Surface positions, triangle counts and decoded texture pixels. Not byte-identical skeleton/weights or a self-intersection certificate.'}
# Quantify the worst actual-export edge, keeping tiny-edge scale visible.
z=np.load(base/'run/retained_mesh/quality/glb_reimport.npz');v=z['verts'];from animagic import vcache;v=vcache.to_zup(v,str(z['up']))
e=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),1),axis=0);length=np.linalg.norm(r.verts_world[e[:,0]]-r.verts_world[e[:,1]],axis=-1);good=length>r.diag*1e-6;e=e[good];length=length[good];strain=abs(np.linalg.norm(v[:,e[:,0]]-v[:,e[:,1]],axis=-1)/length-1)*100
f,j=np.unravel_index(strain.argmax(),strain.shape);surface['worst_edge']={'frame':int(f),'edge':e[j].tolist(),'rest_positions':r.verts_world[e[j]].tolist(),'rest_length':float(length[j]),'peak_strain_pct':float(strain[f,j]),'posed_length':float(np.linalg.norm(v[f,e[j,0]]-v[f,e[j,1]]))}
(root/'surface_check.json').write_text(json.dumps(surface,indent=2)+'\n');print(json.dumps(surface,indent=2))
