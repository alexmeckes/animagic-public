"""Whole-action source, contact and mesh review of procedural fall candidates."""
import sys,json
from pathlib import Path
import numpy as np,cv2,torch
from PIL import Image,ImageDraw
from salvage_collapse_fall import ROOT,OUT,old,Template
from salvage_procedural_fall import BASE,Renderer,foreground
from review_h3_fall import encode

def audit():
    r,c,_,_=old.read_inputs();m=old.Model(r,c);rr=Renderer();rr.labels[:]=1
    rows=json.loads((old.OUT/'annotations.json').read_text())['labels'];dom=r.weights.argmax(1)
    coeff=r.weights[:,:,None]*(r.verts_arm[:,None,:]-r.heads[None,:,:])
    edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0)
    rest=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);valid=rest>1e-5;edges=edges[valid];rest=rest[valid]
    targets={};cap=cv2.VideoCapture(str(old.SOURCE))
    for f in [0,15,30,45,53,68,90,118]:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,bgr=cap.read();assert ok
        targets[f]=cv2.resize(foreground(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)),(640,360),interpolation=cv2.INTER_NEAREST).astype(bool)
    cap.release();report={};sheet=Image.new('RGB',(1280,4*390),'white');draw=ImageDraw.Draw(sheet)
    for name,path in [('baseline',BASE),('previous',ROOT/'experiments/out/salvage_procedural_fall/candidate.npz'),('default',OUT/'default.npz')]+([('candidate',OUT/'candidate.npz')] if (OUT/'candidate.npz').exists() else []):
        z=np.load(path);G=z['R'];P=z['position'];uv=m.project(torch.tensor(z['points'])).numpy()
        verts=np.einsum('tjab,njb->tna',G,coeff)+np.einsum('nj,tja->tna',r.weights,P)
        np.savez_compressed(OUT/(name+'-mesh.npz'),verts=verts,faces=r.faces,fps=24)
        errors=[dict(frame=x['frame'],point=x['point'],split=x['split'],error=float(np.linalg.norm(uv[x['frame'],m.point_names.index(x['point'])]-x['uv'])))for x in rows]
        summary={s:dict(mean=float(np.mean([x['error']for x in errors if x['split']==s])),max=float(max(x['error']for x in errors if x['split']==s)))for s in ['fit','heldout']}
        stretch=np.linalg.norm(verts[:,edges[:,0]]-verts[:,edges[:,1]],axis=-1)/rest
        for group,ids in [('arms',[13,14,15,19,20,21]),('legs',[1,2,3,4,5,6,7,8]),('head',[16,17])]:
            e=np.isin(dom[edges],ids).any(1);summary[group+'_stretch_p99']=float(np.percentile(stretch[:,e],99));summary[group+'_stretch_max']=float(stretch[:,e].max())
        floor=float(r.verts_arm[:,2].min());penetration=np.maximum(0,floor-verts[...,2])
        summary['mesh_penetration_max']=float(penetration.max());summary['frames_over_1cm_penetration']=int((penetration.max(1)>.01).sum())
        for label,bone in [('L_hand',15),('R_hand',21)]:
            hand=verts[:,dom==bone];height=hand[...,2].min(-1)-floor;speed=np.linalg.norm(np.diff(hand,axis=0)[...,:2]*24,axis=-1)
            held=np.r_[np.arange(50,62),np.arange(74,120)];pairs=np.r_[np.arange(50,61),np.arange(74,119)]
            summary[label]=dict(penetration_max=float(np.maximum(0,-height).max()),source_support_height_mean_abs=float(abs(height[held]).mean()),source_support_material_speed_mean=float(speed[pairs].mean()))
        lengths=np.linalg.norm(P[:,1:]-P[:,np.array(r.parents[1:])],axis=-1);reference=np.linalg.norm(r.heads[1:]-r.heads[np.array(r.parents[1:])],axis=-1)
        summary['bone_length_error']=float(abs(lengths-reference).max());summary['rotation_determinant_error']=float(abs(np.linalg.det(G)-1).max())
        assert summary['bone_length_error']<1e-8 and summary['rotation_determinant_error']<1e-8
        summary['mesh_acceleration_max']=float(np.linalg.norm(np.diff(verts,n=2,axis=0)*24**2,axis=-1).max())
        summary['terminal_frame110_119_motion_max']=float(np.linalg.norm(verts[110:]-verts[110],axis=-1).max())
        sil=[]
        for f,t in targets.items():
            mask=rr.render(verts[f],False)>0;sil.append(dict(frame=f,error=1-float((mask&t).sum()/max(1,(mask|t).sum()))))
        summary['source_silhouette_error_mean']=float(np.mean([x['error']for x in sil]));summary['silhouette_rows']=sil;summary['rows']=errors;report[name]=summary
        if name=='candidate':
            cap=cv2.VideoCapture(str(old.SOURCE))
            for row,f in enumerate([30,45,53,68]):
                cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,bgr=cap.read();assert ok
                source=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(source)
                joints=uv[f,:22]
                for j,parent in enumerate(r.parents):
                    if parent>=0:d.line([tuple(joints[parent]),tuple(joints[j])],fill='red',width=3)
                sheet.paste(source.resize((640,360)),(0,row*390+30));draw.text((8,row*390+8),f'Source + fitted skeleton | frame{f}',fill='black')
                draw.text((648,row*390+8),'Candidate source projection; hidden limbs remain inferred',fill='black')
                canvas=Image.new('RGB',(1280,720),'white');d=ImageDraw.Draw(canvas)
                for j,parent in enumerate(r.parents):
                    if parent>=0:d.line([tuple(joints[parent]),tuple(joints[j])],fill='black',width=4)
                sheet.paste(canvas.resize((640,360)),(640,row*390+30))
            cap.release()
    sheet.save(OUT/'skeleton-review.jpg');old.save(OUT/'metrics.json',report)
    print(json.dumps({k:{a:b for a,b in v.items()if a not in ['rows','silhouette_rows']}for k,v in report.items()},indent=2))

def package():
    source=cv2.VideoCapture(str(old.SOURCE));writers={}
    for n,size in [('comparison',(1280,780)),('other-view',(1280,420))]:writers[n]=cv2.VideoWriter(str(OUT/(n+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),24,size)
    phases=[]
    for f in range(120):
        ok,bgr=source.read();assert ok;im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).resize((640,360))
        canvas=Image.new('RGB',(1280,780),'white');d=ImageDraw.Draw(canvas)
        tiles=[('AI source',im),('Previous procedural fit',Image.open(ROOT/f'experiments/out/salvage_procedural_fall/mesh_frames/candidate_side/{f:04d}.png')),('Authored reach/catch/collapse seed',Image.open(OUT/f'mesh_frames/default_side/{f:04d}.png')),('Fitted reach/catch/collapse',Image.open(OUT/f'mesh_frames/candidate_side/{f:04d}.png'))]
        for i,(label,pic)in enumerate(tiles):
            x=i%2*640;y=i//2*390;canvas.paste(pic,(x,y+30));d.text((x+8,y+8),f'{label} | {f/24:.2f}s',fill='black')
        writers['comparison'].write(cv2.cvtColor(np.array(canvas),cv2.COLOR_RGB2BGR))
        if f in [30,45,53,68,90]:phases.append(canvas.resize((960,585)))
        other=Image.new('RGB',(1280,420),'white');d=ImageDraw.Draw(other)
        for i,(name,path)in enumerate([('Previous procedural fit',ROOT/f'experiments/out/salvage_procedural_fall/mesh_frames/candidate_orthogonal/{f:04d}.png'),('Whole-action template fit',OUT/f'mesh_frames/candidate_orthogonal/{f:04d}.png')]):
            other.paste(Image.open(path),(i*640,30));d.text((i*640+8,8),f'{name} | {f/24:.2f}s',fill='black')
        d.text((8,399),'Alternate mesh view; template supplies hidden motion. Original binding unchanged.',fill='black')
        writers['other-view'].write(cv2.cvtColor(np.array(other),cv2.COLOR_RGB2BGR))
    for n,w in writers.items():w.release();encode(OUT/(n+'.avi'))
    sheet=Image.new('RGB',(960,len(phases)*585),'white')
    for i,im in enumerate(phases):sheet.paste(im,(0,i*585))
    sheet.save(OUT/'mesh-phases.jpg')
    sheet=Image.new('RGB',(1280,780),'white');d=ImageDraw.Draw(sheet)
    for i,f in enumerate([45,53,68,90]):
        x=i%2*640;y=i//2*390;sheet.paste(Image.open(OUT/f'mesh_frames/candidate_orthogonal/{f:04d}.png'),(x,y+30));d.text((x+8,y+8),f'Candidate alternate view | frame{f}',fill='black')
    sheet.save(OUT/'alternate-phases.jpg')

if __name__=='__main__':audit()if sys.argv[1]=='audit'else package()
