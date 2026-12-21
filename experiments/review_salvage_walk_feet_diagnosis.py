"""Synchronized source, x-ray skeleton, skinned boots and rigid-boot control."""
from pathlib import Path
import json,sys,subprocess
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_feet_diagnosis import OUT,BASE,CHAR,WALK
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
COLORS=[(25,123,214),(224,112,24)]

def main():
 r=load_rig(CHAR/'rig/rig_data.npz');z=np.load(OUT/'diagnostic.npz');P=z['position'];fps=float(z['fps']);metrics=json.loads((OUT/'metrics.json').read_text());config=json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high'];other=json.loads((ROOT/'experiments/out/salvage_curve_fall/blender_render_audit.json').read_text())['orthogonal_matrix'];info=json.loads(Path(json.loads((WALK/'stages.json').read_text())['inputs']['conditioning']).read_text());cap=cv2.VideoCapture(str(WALK/'reference.mp4'));source=[]
 while True:
  ok,im=cap.read()
  if not ok:break
  source.append(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize((640,360)))
 cap.release();floor=float(r.verts_arm[:,2].min())
 # Fixed crops encompass the full lower-body trajectory, reused for source/mesh/proxy.
 crop=(190,165,445,350)
 for view in ['side','orthogonal']:
  c=dict(config)
  if view=='orthogonal':c.update(matrix_world=other,lens_mm=33)
  camera=PinholeCamera.from_blender(c).cropped(.5,0,0,640,360)
  def skeleton(im,t):
   d=ImageDraw.Draw(im);uv=camera.project(P[t])
   d.line([tuple(uv[1]),tuple(uv[5])],fill=(90,90,90),width=2)
   for side,chain in enumerate([[1,2,3,4],[5,6,7,8]]):
    for a,b in zip(chain[:-1],chain[1:]):d.line([tuple(uv[a]),tuple(uv[b])],fill=COLORS[side],width=3)
    for j in chain:
     x,y=uv[j];d.ellipse((x-3,y-3,x+3,y+3),fill=COLORS[side],outline='white')
   return im
  def bootpanel(t,rigid):
   im=Image.new('RGB',(640,360),'white');d=ImageDraw.Draw(im)
   for v in np.arange(-.6,.61,.1):
    for a,b in [([v,-.6,floor],[v,.6,floor]),([-.6,v,floor],[.6,v,floor])]:d.line([tuple(x)for x in camera.project([a,b])],fill=(220,220,220),width=1)
   triangles=[]
   for s,side in enumerate(['L','R']):
    ids=z[side+'_ids'];v=z[side+'_rigid'][t] if rigid else z['actual_vertices'][t,ids];remap=np.full(len(r.verts_arm),-1);remap[ids]=np.arange(len(ids));faces=remap[r.faces];faces=faces[(faces>=0).all(1)];uv=camera.project(v);depth=camera.to_camera(v)[:,2];light=np.array([.2,-.6,.8]);light/=np.linalg.norm(light)
    for tri in faces:
     normal=np.cross(v[tri[1]]-v[tri[0]],v[tri[2]]-v[tri[0]]);normal/=max(np.linalg.norm(normal),1e-12);shade=.60+.4*abs(normal@light);color=tuple(int(x*shade)for x in COLORS[s]);triangles.append((float(depth[tri].mean()),[tuple(x)for x in uv[tri]],color))
   for _,poly,color in sorted(triangles,key=lambda x:x[0]):d.polygon(poly,fill=color)
   return skeleton(im,t)
  folder=OUT/view;folder.mkdir(exist_ok=True);phases=[]
  for t,f in enumerate(info['selected_indices']):
   mesh=Image.open(BASE/'mesh_frames'/f'candidate_{view}'/f'{t:04d}.png').convert('RGB');plain=mesh.copy();mesh=skeleton(mesh,t)
   panels=[('AI source | same time' if view=='side' else 'Current mesh | alternate view',source[f] if view=='side' else plain),('Current mesh + x-ray leg skeleton',mesh),('Rigid boots + SAME leg motion (control)',bootpanel(t,True)),('Current skinned boots + SAME leg motion',bootpanel(t,False))]
   canvas=Image.new('RGB',(1280,1000),'white');d=ImageDraw.Draw(canvas)
   for k,(label,im) in enumerate(panels):
    x=(k%2)*640;y=(k//2)*500;im=im.crop(crop);scale=min(620/im.width,435/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)));canvas.paste(im,(x+(640-im.width)//2,y+40));d.text((x+12,y+10),f'{label} | {t/fps:.2f}s',fill='black')
   d.text((12,972),'Blue = L / near leg; orange = R / far leg. Grid = assumed rest floor. X-ray bones ignore occlusion.',fill='black');canvas.save(folder/f'{t:04d}.png')
   if t in [16,20,24,28,32,37]:phases.append(canvas.resize((640,500)))
  sheet=Image.new('RGB',(1280,1500),'white')
  for k,im in enumerate(phases):sheet.paste(im,((k%2)*640,(k//2)*500))
  sheet.save(OUT/(view+'-step-phases.jpg'))
  for name,start,count,rate in [(view+'-full',0,64,fps),(view+'-step',16,22,fps),(view+'-step-slow',16,22,fps/2)]:
   subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(rate),'-start_number',str(start),'-i',str(folder/'%04d.png'),'-frames:v',str(count),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/(name+'.mp4'))],check=True)
 # Standalone scientific plot: full-clip actual/rigid floor heights and boot shape residual.
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,2,figsize=(12,6.5),sharex=True)
 for s,side in enumerate(['L','R']):
  rows=metrics[side]['frames'];t=np.arange(64)/fps
  axes[0,s].plot(t,[x['actual_min_height']for x in rows],label='Current skin',lw=2)
  axes[0,s].plot(t,[x['rigid_min_height']for x in rows],label='Rigid boot control',ls='--',color='orange');axes[0,s].axhline(0,color='black',lw=1);axes[0,s].set_title(side+' boot: height above assumed floor');axes[0,s].set_ylabel('Rig units');axes[0,s].legend()
  axes[1,s].plot(t,[x['shape_residual_rms']for x in rows],label='RMS shape difference');axes[1,s].plot(t,[x['shape_residual_max']for x in rows],label='Worst vertex');axes[1,s].set_title('Shape error after best rigid alignment');axes[1,s].set_ylabel('Rig units');axes[1,s].set_xlabel('Seconds');axes[1,s].legend()
  for ax in axes[:,s]:ax.axvspan(16/fps,37/fps,color='gray',alpha=.12);ax.grid(alpha=.2)
 fig.suptitle('Frozen walking motion: floor error persists when boots cannot deform');fig.tight_layout();fig.savefig(OUT/'feet-diagnosis.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
