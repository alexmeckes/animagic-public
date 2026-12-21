"""Independent deformation checks and before/after calibration previews."""
import json
import sys
import subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_reference_consistency import OUT,CHAR
from experiments.salvage_goofy_fall import dump
from animagic.rig import load_rig


def audit():
    r=load_rig(CHAR/'rig/rig_data.npz');cases=json.loads((OUT/'cases.json').read_text());rows={}
    coeff=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);dom=r.weights.argmax(1)
    faces=r.faces;edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    rest=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);edges,rest=edges[rest>1e-5],rest[rest>1e-5]
    lengths=np.linalg.norm(r.heads[1:]-r.heads[r.parents[1:]],axis=-1)
    for case in cases:
        tr=OUT/(case+'-truth.npz');truth=np.load(tr) if tr.exists() else None;rows[case]={}
        for v in ['baseline','corrected']:
            z=np.load(OUT/(case+'-'+v+'.npz'));P,R=z['position'],z['R'];assert np.isfinite(P).all() and np.isfinite(R).all()
            error=float(abs(np.linalg.norm(P[:,1:]-P[:,r.parents[1:]],axis=-1)-lengths).max());assert error<1e-10
            orth=float(abs(R@R.swapaxes(-1,-2)-np.eye(3)).max());assert orth<1e-10 and np.linalg.det(R).min()>.999999
            row=dict(bone_length_max_error=error,orthogonality_max_error=orth)
            if truth is not None:
                start=32 if case=='neutral' else 8 if case.endswith('-neutral') else 0
                rel=R[start:,17]@truth['R'][start:,17].swapaxes(-1,-2)
                row['head_orientation_error_deg_mean']=float(np.degrees(Rotation.from_matrix(rel).magnitude()).mean())
            if case=='walk':
                verts=np.einsum('tjab,njb->tna',R,coeff)+np.einsum('nj,tja->tna',r.weights,P)
                ratio=np.linalg.norm(verts[:,edges[:,0]]-verts[:,edges[:,1]],axis=-1)/rest
                row['edge_stretch']={name:dict(p99=float(np.percentile(ratio[:,np.isin(dom[edges],ids).any(1)],99)),maximum=float(ratio[:,np.isin(dom[edges],ids).any(1)].max())) for name,ids in [('legs',[1,2,3,4,5,6,7,8]),('torso',[9,10,11]),('head_neck',[16,17]),('arms',[12,13,14,15,18,19,20,21])]}
            rows[case][v]=row
    dump(OUT/'independent-audit.json',rows)
    print(json.dumps({k:v for k,v in rows.items() if k in ['walk','neutral','side-forward_reach','three_quarter-prone_reach']},indent=2))


def package():
    source=ROOT/'experiments/out/salvage_walk_first';stages=json.loads((source/'stages.json').read_text());conditioning=json.loads(Path(stages['inputs']['conditioning']).read_text());fps=conditioning['fps']
    cap=cv2.VideoCapture(str(source/'reference.mp4'));frames=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        frames.append(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
    cap.release()
    for name in ['comparison','other-view']:
        folder=OUT/name;folder.mkdir(exist_ok=True);phases=[]
        for t,index in enumerate(conditioning['selected_indices']):
            if name=='comparison':
                panels=[('AI source',frames[index]),('Before calibration',Image.open(OUT/f'mesh_frames/walk-baseline_side/{t:04d}.png')),('After calibration',Image.open(OUT/f'mesh_frames/walk-corrected_side/{t:04d}.png'))];width=426;height=280
            else:
                panels=[(label,Image.open(OUT/f'mesh_frames/walk-{v}_orthogonal/{t:04d}.png')) for v,label in [('baseline','Before: alternate view'),('corrected','After: alternate view')]];width=640;height=400
            canvas=Image.new('RGB',(1280,height),'white');d=ImageDraw.Draw(canvas)
            for col,(label,im) in enumerate(panels):
                h=240 if width==426 else 360;canvas.paste(im.resize((width,h)),(col*width,30));d.text((col*width+8,8),f'{label} | {t/fps:.2f}s',fill='black')
            canvas.save(folder/f'{t:04d}.png')
            if t in [0,18,36,54]:phases.append(canvas)
        sheet=Image.new('RGB',(1280,height*4),'white')
        for i,im in enumerate(phases):sheet.paste(im,(0,i*height))
        sheet.save(OUT/(name+'-phases.jpg'))
        for suffix,rate in [('',fps),('-slow',fps/2)]:
            subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(rate),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/(name+suffix+'.mp4'))],check=True)
    for view in ['side','orthogonal']:
        cases=[('neutral',32),('side-left_step',8),('side-forward_reach',8),('three_quarter-prone_reach',8)]
        sheet=Image.new('RGB',(1280,1120),'white');d=ImageDraw.Draw(sheet)
        for row,(case,f) in enumerate(cases):
            for col,(v,label) in enumerate([('truth','Known pose'),('baseline','Before'),('corrected','After')]):
                im=Image.open(OUT/f'mesh_frames/{case}-{v}_{view}/{f:04d}.png');sheet.paste(im.resize((426,240)),(col*426,row*280+30));d.text((col*426+5,row*280+8),f'{case} | {label}',fill='black')
        sheet.save(OUT/('controls-'+view+'.jpg'))


if __name__=='__main__':audit() if sys.argv[1]=='audit' else package()
