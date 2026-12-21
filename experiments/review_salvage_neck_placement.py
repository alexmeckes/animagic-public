"""Original source, head-facing, visibility and fixed-body regression review."""
from pathlib import Path
import json,cv2,numpy as np,torch
from PIL import Image,ImageDraw
from salvage_facing_features import ROOT,old,BASE,OBS,Model,visibility
from salvage_neck_placement import OUT
from salvage_head_structure import OUT as PRIOR
from review_h3_fall import encode

def audit():
    rig,cam,_,_=old.read_inputs();m=Model(rig,cam)
    labels=json.loads((old.OUT/'annotations.json').read_text())['labels']
    coeff=rig.weights[:,:,None]*(rig.verts_arm[:,None,:]-rig.heads[None,:,:])
    dom=rig.weights.argmax(1);hands=np.isin(dom,[15,21]);head=dom==17
    edges=np.unique(np.sort(np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]]),axis=1),axis=0)
    rest=np.linalg.norm(rig.verts_arm[edges[:,0]]-rig.verts_arm[edges[:,1]],axis=1);valid=rest>1e-5;edges=edges[valid];rest=rest[valid]
    he=head[edges].any(1);floor=float(rig.verts_arm[:,2].min());report={}
    base=np.load(BASE)
    overlay=Image.new('RGB',(1280,1170),'white');d=ImageDraw.Draw(overlay)
    for row,name in enumerate(['baseline','facing','placement']):
        z=base if name=='baseline'else np.load(PRIOR/'structure.npz')if name=='facing'else np.load(OUT/(name+'.npz'))
        with torch.no_grad():G,P,points,samples=m.evaluate(torch.tensor(z['local']),torch.tensor(z['position'][:,0]));features=m.features(G,P)
        verts=np.einsum('tjab,njb->tna',G.numpy(),coeff)+np.einsum('nj,tja->tna',rig.weights,P.numpy())
        np.savez_compressed(OUT/(name+'-mesh.npz'),verts=verts,faces=rig.faces)
        uv=m.project(points).numpy();fuv=m.project(features).numpy()
        rows=[dict(frame=r['frame'],point=r['point'],split=r['split'],error=float(np.linalg.norm(uv[r['frame'],m.point_names.index(r['point'])]-r['uv'])))for r in labels]
        summary={s:float(np.mean([r['error']for r in rows if r['split']==s]))for s in ['fit','heldout']}
        summary['frame60_head']=[r for r in rows if r['frame']==60 and r['point']in ['nose','crown']]
        summary['feature_fit_mean']=float(np.mean([np.linalg.norm(fuv[f,i]-OBS[f][n])for f in OBS for i,n in enumerate(['nose','brim'])]))
        lengths=np.linalg.norm(verts[:,edges[:,0]]-verts[:,edges[:,1]],axis=-1)/rest
        summary.update(hand_penetration_max=float(np.maximum(0,floor-verts[:,hands,2]).max()),mesh_penetration_max=float(np.maximum(0,floor-verts[...,2]).max()),
            head_edge_stretch_p99=float(np.percentile(lengths[39:68,he],99)),head_edge_stretch_max=float(lengths[39:68,he].max()),
            head_vertex_acceleration_max=float(np.linalg.norm(np.diff(verts[:,head],n=2,axis=0)*24**2,axis=-1).max()),
            visibility={str(f):visibility(m,verts[f],features.numpy()[f])for f in OBS},rows=rows)
        if name=='baseline':basev=verts.copy()
        else:
            protected=(rig.weights[:,16]+rig.weights[:,17])==0
            summary.update(nonhead_local_max_error=float(abs(z['local'][:,np.r_[0:16,18:22]]-base['local'][:,np.r_[0:16,18:22]]).max()),
                fixed_body_positions_error=float(abs(z['position'][:,np.r_[0:17,18:22]]-base['position'][:,np.r_[0:17,18:22]]).max()),
                protected_mesh_error=float(abs(verts[:,protected]-basev[:,protected]).max()),
                hand_mesh_error=float(abs(verts[:,hands]-basev[:,hands]).max()),
                unchanged_frames_error=float(abs(verts[np.r_[0:39,68:120]]-basev[np.r_[0:39,68:120]]).max()))
            assert max(summary[k]for k in ['nonhead_local_max_error','fixed_body_positions_error','protected_mesh_error','hand_mesh_error','unchanged_frames_error'])<1e-9
        assert np.max(abs(np.linalg.det(G.numpy())-1))<1e-10
        head_reference=np.load(PRIOR/'structure.npz')
        if name!='baseline':
            summary['locked_head_global_rotation_error']=float(abs(z['R'][:,17]-head_reference['R'][:,17]).max())
            assert summary['locked_head_global_rotation_error']<1e-10
        neck_edges=np.isin(dom[edges],[16,17]).any(1)
        summary['neck_head_edge_stretch_p99']=float(np.percentile(lengths[39:68,neck_edges],99))
        summary['neck_head_edge_stretch_max']=float(lengths[39:68,neck_edges].max())
        reference=np.linalg.norm(rig.heads[1:]-rig.heads[np.array(rig.parents[1:])],axis=-1)
        posed=np.linalg.norm(z['position'][:,1:]-z['position'][:,np.array(rig.parents[1:])],axis=-1)
        summary['bone_length_max_error']=float(abs(posed-reference).max())
        assert summary['bone_length_max_error']<1e-10
        report[name]=summary
        for col,f in enumerate([53,60]):
            im=Image.open(OUT/f'source-{f:03d}.png').convert('RGB');draw=ImageDraw.Draw(im)
            for i,color in enumerate(['red','yellow']):
                x,y=fuv[f,i];draw.ellipse((x-5,y-5,x+5,y+5),fill=color)
                if f in OBS:
                    x,y=OBS[f][['nose','brim'][i]];draw.ellipse((x-12,y-12,x+12,y+12),outline=color,width=3)
            overlay.paste(im.resize((640,360)),(col*640,row*390+30));d.text((col*640+8,row*390+8),f'{name} | frame {f} | red nose, yellow cap brim',fill='black')
    overlay.save(OUT/'feature-overlay.jpg');old.save(OUT/'metrics.json',report)
    print(json.dumps({k:{a:b for a,b in v.items()if a not in ['rows','visibility']}for k,v in report.items()},indent=2))

def package():
    cap=cv2.VideoCapture(str(old.SOURCE));writers={}
    for name,size in [('comparison',(1280,780)),('other-view',(1280,420))]:writers[name]=cv2.VideoWriter(str(OUT/(name+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),24,size)
    phases=[]
    for f in range(120):
        ok,bgr=cap.read();assert ok
        source=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).resize((640,360))
        baseline=Image.open(ROOT/f'experiments/out/salvage_curve_fall/mesh_frames/candidate_side/{f:04d}.png')
        canvas=Image.new('RGB',(1280,780),'white');d=ImageDraw.Draw(canvas)
        for i,(name,im)in enumerate([('AI source',source),('Frozen curve baseline',baseline),('Previous facing estimate',Image.open(PRIOR/f'mesh_frames/structure_side/{f:04d}.png')),('Neck placement, same head facing',Image.open(OUT/f'mesh_frames/placement_side/{f:04d}.png'))]):
            x=i%2*640;y=i//2*390;canvas.paste(im,(x,y+30));d.text((x+8,y+8),f'{name} | {f/24:.2f}s',fill='black')
        writers['comparison'].write(cv2.cvtColor(np.array(canvas),cv2.COLOR_RGB2BGR))
        if f in [45,53,60,64]:phases.append(canvas.resize((960,585)))
        other=Image.new('RGB',(1280,420),'white');d=ImageDraw.Draw(other)
        for i,n in enumerate(['facing','placement']):
            other.paste(Image.open(PRIOR/f'mesh_frames/structure_orthogonal/{f:04d}.png' if n=='facing'else OUT/f'mesh_frames/placement_orthogonal/{f:04d}.png'),(i*640,30));d.text((i*640+8,8),f'{n} | alternate view | {f/24:.2f}s',fill='black')
        d.text((8,399),'Diagnostic head correction. Body, arms and skin unchanged. Alternate camera is not observed truth.',fill='black')
        writers['other-view'].write(cv2.cvtColor(np.array(other),cv2.COLOR_RGB2BGR))
    for n,w in writers.items():w.release();encode(OUT/(n+'.avi'))
    sheet=Image.new('RGB',(960,2340),'white')
    for i,im in enumerate(phases):sheet.paste(im,(0,i*585))
    sheet.save(OUT/'mesh-phases.jpg')
    sheet=Image.new('RGB',(1280,780),'white');d=ImageDraw.Draw(sheet)
    for i,(f,n)in enumerate([(53,'facing'),(53,'placement'),(60,'facing'),(60,'placement')]):
        x=i%2*640;y=i//2*390;sheet.paste(Image.open(PRIOR/f'mesh_frames/structure_orthogonal/{f:04d}.png' if n=='facing'else OUT/f'mesh_frames/placement_orthogonal/{f:04d}.png'),(x,y+30));d.text((x+8,y+8),f'{n} | frame {f}',fill='black')
    sheet.save(OUT/'alternate-phases.jpg')

if __name__=='__main__':
    import sys
    audit()if sys.argv[1]=='audit'else package()
