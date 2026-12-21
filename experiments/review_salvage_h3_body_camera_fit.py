"""Compare original-source fidelity, independent view and mesh changes for H3 fit."""
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw
from salvage_h3_body_camera_fit import ROOT,OUT,BASE,H3,ARM,ACTIVE,RegionModel,novel_project
from experiments import salvage_landmark_fall as old
from review_h3_fall import encode


def audit():
    rig,cam,_,_=old.read_inputs();m=RegionModel(rig,cam)
    labels=json.loads((old.OUT/'annotations.json').read_text())['labels']
    base=np.load(BASE);motions={'baseline':base,'previous_h3':np.load(ROOT/'experiments/out/salvage_h3_region_fit/h3.npz'),**{name:np.load(OUT/(name+'.npz'))for name in ['source_only','h3']}}
    dom=rig.weights.argmax(1)
    coeff=rig.weights[:,:,None]*(rig.verts_arm[:,None,:]-rig.heads[None,:,:])
    edges=np.unique(np.sort(np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]]),axis=1),axis=0)
    rest=np.linalg.norm(rig.verts_arm[edges[:,0]]-rig.verts_arm[edges[:,1]],axis=1)
    edges=edges[rest>1e-5];rest=rest[rest>1e-5]
    arm_edges=np.isin(dom[edges],ARM).any(1)
    camera={k:torch.tensor(v,dtype=torch.float64)for k,v in json.loads((OUT/'inferred-camera.json').read_text()).items()if k in ['axes','scale','offset']}
    report={};overlay=Image.new('RGB',(1344,4*400),'white');drawer=ImageDraw.Draw(overlay)
    generated=Image.open(H3/'raw-123.png').convert('RGB')
    for row,(name,z)in enumerate(motions.items()):
        local=torch.tensor(z['local']);root=torch.tensor(z['position'][:,0])
        with torch.no_grad():G,P,points,samples=m.evaluate(local,root);surface=m.surfaces(G,P)
        verts=np.einsum('tjab,njb->tna',G.numpy(),coeff)+np.einsum('nj,tja->tna',rig.weights,P.numpy())
        np.savez_compressed(OUT/(name+'-mesh.npz'),verts=verts,faces=rig.faces,fps=24)
        uv=m.project(points).numpy()
        rows=[dict(frame=r['frame'],point=r['point'],split=r['split'],error=float(np.linalg.norm(uv[r['frame'],m.point_names.index(r['point'])]-r['uv'])))for r in labels]
        summary={}
        for split in ['fit','heldout']:
            err=[r['error']for r in rows if r['split']==split];summary[split]=dict(mean=float(np.mean(err)),max=float(max(err)))
        for side in ['L','R']:
            err=[r['error']for r in rows if r['split']=='heldout' and r['point'] in [side+'_Upperarm',side+'_Forearm',side+'_Hand',side+'_palm']]
            summary[side+'_arm_heldout']=dict(mean=float(np.mean(err)),max=float(max(err)),count=len(err))
        changed=[r for r in rows if r['frame']==60 and r['point'] in [rig.bone_names[j]for j in ARM]+['L_palm','R_palm']]
        lengths=np.linalg.norm(verts[:,edges[:,0]]-verts[:,edges[:,1]],axis=-1)/rest
        floor=float(rig.verts_arm[:,2].min());hands=np.isin(dom,[15,21])
        summary.update(landing_adjacent_heldout_frame60=changed,
            mesh_penetration_max=float(np.maximum(0,floor-verts[...,2]).max()),
            hand_penetration_max=float(np.maximum(0,floor-verts[:,hands,2]).max()),
            arm_edge_ratio_p99=float(np.percentile(lengths[39:68,arm_edges],99)),arm_edge_ratio_max=float(lengths[39:68,arm_edges].max()),
            hand_vertex_acceleration_max=float(np.linalg.norm(np.diff(verts[:,hands],n=2,axis=0)*24**2,axis=-1).max()),
            proper_rotations_max_error=float(abs(np.linalg.det(G.numpy())-1).max()),rows=rows)
        if name in ['source_only','h3']:
            nonarm=[j for j in range(22)if j not in ACTIVE]
            summary['fixed_inactive_local_error']=float(abs(z['local'][:,nonarm]-base['local'][:,nonarm]).max())
            summary['fixed_root_error']=float(abs(z['position'][:,0]-base['position'][:,0]).max())
            untouched=np.r_[np.arange(39),np.arange(68,120)]
            summary['unchanged_frames_position_error']=float(abs(z['position'][untouched]-base['position'][untouched]).max())
            assert summary['fixed_inactive_local_error']==0 and summary['fixed_root_error']==0 and summary['unchanged_frames_position_error']<1e-10
        assert summary['proper_rotations_max_error']<1e-10
        report[name]=summary
        # Novel overlay makes the camera assumption and data fit visible.
        if name in ['source_only','h3']:
            camera={k:torch.tensor(v,dtype=torch.float64)for k,v in json.loads((OUT/(name+'-camera.json')).read_text()).items()}
        im=generated.copy();d=ImageDraw.Draw(im)
        for s,color in zip(m.slices+[m.head_slice],['cyan','orange','magenta']):
            for x,y in novel_project(surface[53,s],camera).numpy():d.ellipse((x-2,y-2,x+2,y+2),fill=color)
        im.thumbnail((672,384));overlay.paste(im,(0,row*400+16))
        source_frame=cv2.VideoCapture(str(old.SOURCE));source_frame.set(cv2.CAP_PROP_POS_FRAMES,53);ok,bgr=source_frame.read();assert ok
        im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(im)
        for s,color in zip(m.slices+[m.head_slice],['cyan','orange','magenta']):
            for x,y in m.project(surface[53,s]).numpy():d.ellipse((x-2,y-2,x+2,y+2),fill=color)
        im.thumbnail((672,384));overlay.paste(im,(672,row*400+16))
        drawer.text((8,row*400),name+' | H3 inferred camera',fill='black');drawer.text((680,row*400),name+' | original source camera',fill='black')
    overlay.save(OUT/'projection-overlay.jpg')
    old.save(OUT/'metrics.json',report)
    print(json.dumps({name:{k:v for k,v in r.items()if k not in ['rows','landing_adjacent_heldout_frame60']}for name,r in report.items()},indent=2))


def package():
    source=cv2.VideoCapture(str(old.SOURCE));writers={}
    for name,size in [('comparison',(1280,780)),('other-view',(1280,420))]:
        writers[name]=cv2.VideoWriter(str(OUT/(name+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),24,size);assert writers[name].isOpened()
    sheets=[]
    for f in range(120):
        ok,bgr=source.read();assert ok
        source_im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).resize((640,360))
        baseline=Image.open(ROOT/f'experiments/out/salvage_h3_region_fit/mesh_frames/h3_side/{f:04d}.png').convert('RGB')
        canvas=Image.new('RGB',(1280,780),'white');d=ImageDraw.Draw(canvas)
        items=[('AI source',source_im),('Previous H3 arm-only fit',baseline),('Source-only body + arms',Image.open(OUT/f'mesh_frames/source_only_side/{f:04d}.png')),('H3 + source body/camera + arms',Image.open(OUT/f'mesh_frames/h3_side/{f:04d}.png'))]
        for i,(name,im)in enumerate(items):
            x=i%2*640;y=i//2*390;canvas.paste(im,(x,y+30));d.text((x+8,y+8),f'{name} | source {f/24:.2f}s',fill='black')
        writers['comparison'].write(cv2.cvtColor(np.array(canvas),cv2.COLOR_RGB2BGR))
        if f in [45,53,60,68]:sheets.append(canvas.resize((960,585)))
        other=Image.new('RGB',(1280,420),'white');d=ImageDraw.Draw(other)
        for i,name in enumerate(['source_only','h3']):
            other.paste(Image.open(OUT/f'mesh_frames/{name}_orthogonal/{f:04d}.png'),(i*640,30));d.text((i*640+8,8),f'{name} | alternate rendered view | {f/24:.2f}s',fill='black')
        d.text((8,399),'Diagnostic inferred poses, unchanged skin. This view is not an observed ground-truth camera.',fill='black')
        writers['other-view'].write(cv2.cvtColor(np.array(other),cv2.COLOR_RGB2BGR))
    for name,writer in writers.items():writer.release();encode(OUT/(name+'.avi'))
    sheet=Image.new('RGB',(960,585*len(sheets)),'white')
    for i,im in enumerate(sheets):sheet.paste(im,(0,585*i))
    sheet.save(OUT/'mesh-phases.jpg')
    diagnostic_sheets()
    paths=[Path(__file__),ROOT/'experiments/render_salvage_h3_body_camera_fit.py',ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz']
    paths += [OUT/n for n in ['protocol.json','source_only.npz','h3.npz','controls.json','metrics.json','projection-overlay.jpg','render-audit.json','comparison.mp4','other-view.mp4','mesh-phases.jpg']]
    old.save(OUT/'review-hashes.json',{str(p.relative_to(ROOT)):old.digest(p)for p in paths})


def diagnostic_sheets():
    rig,cam,_,_=old.read_inputs();m=RegionModel(rig,cam)
    sheet=Image.new('RGB',(1280,780),'white');d=ImageDraw.Draw(sheet)
    for i,(f,name) in enumerate([(53,'source_only'),(53,'h3'),(60,'source_only'),(60,'h3')]):
        x=i%2*640;y=i//2*390
        sheet.paste(Image.open(OUT/f'mesh_frames/{name}_orthogonal/{f:04d}.png'),(x,y+30))
        d.text((x+8,y+8),f'{name} | alternate rendered view | frame {f}',fill='black')
    sheet.save(OUT/'alternate-phases.jpg')
    sheet=Image.new('RGB',(1280,1170),'white');d=ImageDraw.Draw(sheet)
    cap=cv2.VideoCapture(str(old.SOURCE))
    for row,f in enumerate([45,53,60]):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,bgr=cap.read();assert ok
        for col,name in enumerate(['source_only','h3']):
            im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(im)
            z=np.load(OUT/(name+'.npz'));uv=m.project(torch.tensor(z['position'][f])).numpy()
            for j,parent in enumerate(rig.parents):
                if parent>=0:draw.line([tuple(uv[parent]),tuple(uv[j])],fill='red',width=3)
            for x,y in uv:draw.ellipse((x-4,y-4,x+4,y+4),fill='yellow')
            sheet.paste(im.resize((640,360)),(col*640,row*390+30))
            d.text((col*640+8,row*390+8),f'{name} | source projection skeleton | frame {f}',fill='black')
    cap.release();sheet.save(OUT/'skeleton-phases.jpg')


if __name__=='__main__':
    import sys
    audit() if sys.argv[1]=='audit' else package()
