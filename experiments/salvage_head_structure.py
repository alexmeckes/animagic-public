"""Visibility-aware head-region orientation retrieval with temporal selection."""
from pathlib import Path
import sys,json,ctypes,itertools,time
import numpy as np
import cv2,torch,trimesh
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from experiments import salvage_facing_features as previous
from experiments.salvage_h3_region_fit import old,BASE,components
OUT=ROOT/'experiments/out/salvage_head_structure'
FRAMES=[45,49,53,57,64];KNOTS=[38,*FRAMES,68]
ANGLES=np.array(list(itertools.product(range(-90,91,30),[-45,-15,0,15,45],range(-180,180,30))),dtype=float)
ROTATIONS=Rotation.from_euler('xyz',ANGLES,degrees=True).as_matrix()

def canonical(array,box=None):
    if box is None:
        y,x=np.where(array>0);assert len(x);box=(int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1))
    x0,y0,x1,y1=box;crop=array[y0:y1,x0:x1];h,w=crop.shape
    scale=112/max(h,w);hh=max(1,round(h*scale));ww=max(1,round(w*scale))
    out=np.zeros((128,128),np.uint8);out[(128-hh)//2:(128-hh)//2+hh,(128-ww)//2:(128-ww)//2+ww]=cv2.resize(crop,(ww,hh),interpolation=cv2.INTER_NEAREST)
    return out,box

def paint(labels):return np.array([[235,235,235],[244,170,120],[40,160,180],[255,255,255]],np.uint8)[labels]

class Renderer:
    def __init__(self):
        self.rig,self.cam,_,_=old.read_inputs();r=self.rig;self.model=old.Model(r,self.cam)
        g=next(iter(trimesh.load(old.GLB,force='scene').geometry.values()))
        assert np.max(abs(np.c_[g.vertices[:,0],-g.vertices[:,2],g.vertices[:,1]]-r.verts_arm))<2e-7
        assert np.array_equal(g.faces,r.faces)
        im=np.asarray(g.visual.material.baseColorTexture.convert('RGB'));uv=np.asarray(g.visual.uv)[g.faces].mean(1)
        xy=(uv*[im.shape[1]-1,im.shape[0]-1]).astype(int);rgb=im[im.shape[0]-1-xy[:,1],xy[:,0]]
        hsv=cv2.cvtColor(rgb[None],cv2.COLOR_RGB2HSV)[0];center=r.verts_arm[r.faces].mean(1)
        head=r.weights[r.faces,17].mean(1)>.5
        cap=head&(rgb[:,1]>rgb[:,0]*1.15)&(rgb[:,2]>rgb[:,0]*1.1)&(center[:,2]>.76)
        eyes=head&(hsv[:,1]<55)&(hsv[:,2]>170)&(center[:,2]>.7)&(center[:,2]<.785)&(center[:,1]<0)
        self.labels=np.zeros(len(r.faces),np.int32);self.labels[head]=1;self.labels[cap]=2;self.labels[eyes]=3
        self.faces=np.ascontiguousarray(r.faces,dtype=np.int32)
        self.coeff=r.weights[:,:,None]*(r.verts_arm[:,None,:]-r.heads[None,:,:]);self.headcoeff=np.ascontiguousarray(self.coeff[:,17])
        lib=ctypes.CDLL(str(OUT/'raster.dylib'));self.call=lib.raster
        self.call.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_ubyte)]
    def vertices(self,G,P):return np.einsum('jab,njb->na',G,self.coeff)+self.rig.weights@P
    def render(self,verts,normalized=True):
        camera=verts@self.cam.R_wc.T+self.cam.t_wc;depth=-camera[:,2]
        uv=np.stack([(self.cam.cx+self.cam.f_px*camera[:,0]/depth)/2,(self.cam.cy-self.cam.f_px*camera[:,1]/depth)/2,depth],1)
        uv=np.ascontiguousarray(uv);out=np.zeros((360,640),np.uint8)
        self.call(uv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),self.faces.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),self.labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),len(self.faces),640,360,out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
        return canonical(out)[0]if normalized else out
    def bank(self,G,P):
        fixed=self.vertices(G,P)-self.headcoeff@G[17].T
        return np.stack([self.render(fixed+self.headcoeff@R.T)for R in ROTATIONS])

def iou_error(bank,target,valid):
    a=bank&valid;b=target&valid
    return 1-(a&b).sum((-1,-2))/np.maximum((a|b).sum((-1,-2)),1)

def costs(bank,target,rich):
    valid=np.ones_like(target['labels'],bool)
    result=.6*iou_error(bank>0,target['labels']>0,valid);weight=.6
    if rich and target['cap']:
        result+=.4*iou_error(bank==2,target['labels']==2,target['valid']);weight+=.4
    if rich and target['eyes']:
        result+=.2*iou_error(bank==3,target['labels']==3,valid);weight+=.2
    return result/weight

def source_targets():
    targets={}
    for f in FRAMES:
        rgb=cv2.cvtColor(cv2.imread(str(previous.OUT/f'source-{f:03d}.png')),cv2.COLOR_BGR2RGB)
        _,masks=components(rgb,'head');mask=masks[0]
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(mask,contours,-1,1,cv2.FILLED)
        labels=mask.copy();valid=np.ones_like(mask);cap=f in [45,64];eyes=f==64
        if cap:
            yy=np.indices(mask.shape)[0];seam=278 if f==45 else 343
            labels[(mask>0)&(yy<seam)]=2
            valid[(mask>0)&(abs(yy-seam)<10)]=0
        if eyes:
            hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);yy,xx=np.indices(mask.shape)
            eye=(hsv[:,:,1]<70)&(hsv[:,:,2]>170)&(xx>420)&(xx<477)&(yy>330)&(yy<366)&(mask>0)
            labels[eye]=3;assert eye.sum()>15
        norm,box=canonical(labels);nv,_=canonical(valid,box)
        # Everything outside the canonical head crop remains known background.
        nv[norm==0]=1
        targets[f]=dict(labels=norm,valid=nv.astype(bool),cap=cap,eyes=eyes)
        cv2.imwrite(str(OUT/f'source-labels-{f}.png'),cv2.cvtColor(paint(labels),cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(OUT/f'source-canonical-{f}.png'),cv2.cvtColor(paint(norm),cv2.COLOR_RGB2BGR))
    return targets

def prepare():
    assert not (OUT/'protocol.json').exists()
    paths=[Path(__file__),ROOT/'experiments/head_mask_raster.cpp',OUT/'raster.dylib',BASE,old.GLB,old.RIG,old.CAMERA,old.SOURCE,old.OUT/'annotations.json',previous.OUT/'features.npz']
    paths += [previous.OUT/f'source-{f:03d}.png'for f in FRAMES]
    old.save(OUT/'protocol.json',dict(hashes={str(p.relative_to(ROOT)):old.digest(p)for p in paths},
        path='Experimental video reconstruction, Salvage one-shot fall, original SkinTokens character',
        hypothesis='Normalized visibility-aware head/face/cap/eye regions plus temporal global orientation retrieval distinguish facing beyond two projected points.',
        inputs='Original source head silhouettes at45,49,53,57,64. Approximate manual cap/face division at45(y278),64(y343), with20px unknown bands; white eye region only64. Other cap/eye labels unknown.',
        model_regions='Head triangles from skin weights; cap and eye triangles from original atlas colors and coarse anatomy. Visually verify semantic render against textured character. Source neutral texture is not directly matched to asset albedo.',
        budget='One fixed420-orientation bank (7pitch x5roll x12yaw), three off-grid known orientations, source sequence; two DP selections with identical candidates: silhouette-only and added reliable semantic regions. No iterative parameter sweep.',
        control='Known actual-mesh masks at Euler xyz [20,10,-25],[65,-10,35],[-35,20,70]; compare silhouette vs semantics; median rich angular error<=25deg and no worse than silhouette median before real fit.',
        objective='Canonical128x128 preserving aspect, each head centered/maxdimension112. IoU costs: silhouette.6, cap.4 ifknown, eyes.2 ifknown; normalized by active weights. Excludes placement/scale from orientation score. Full-scene depth raster handles occlusion.',
        temporal='Dynamic programming across five frames; pairwise geodesic rotation cost.02*(angle/.5)^2*(7/frame_delta), endpoint original global head at38,68. Absolute global head orientations, smoothstep Slerp between knots.',
        fixed='Body, neck, joint positions, source camera, skin, arms, legs fixed. Head local rotation derived from selected global orientation and unchanged parent. No change outside39..67.',
        evidence='Manual source semantic interpretation with unknown bands; assumed camera, geometry/atlas and temporal prior. Hidden depth and true head pose remain unknown. Eye appearance in generated video may drift.',
        evaluation='Raw original-source heldout landmarks at8,38,60,105 excluded from retrieval; normalized structural score separately; full mesh fixed-body checks, head strain, acceleration, both-view actual-mesh review. Numerical success does not approve animation.',
        services='Local CPU compiled rasterizer, NumPy/Torch FK and Blender review; no new fal/SkinTokens/GPU inference, no skin repair or export.'))

def run():
    for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert old.digest(ROOT/p)==h,p
    assert not (OUT/'structure.npz').exists();torch.set_num_threads(2)
    rr=Renderer();r=rr.rig;m=rr.model
    # Independent raster basics: near triangle occludes far regardless of order.
    truthlocal=np.eye(3)[None,None].repeat(22,axis=1);root=r.heads[0][None]
    with torch.no_grad():G,P,points,_=m.evaluate(torch.tensor(truthlocal),torch.tensor(root))
    bank=rr.bank(G.numpy()[0],P.numpy()[0]);np.save(OUT/'neutral-bank.npy',bank)
    control=[];images=[]
    for angles in [[20,10,-25],[65,-10,35],[-35,20,70]]:
        truth=G.numpy()[0].copy();truth[17]=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
        target=rr.render(rr.vertices(truth,P.numpy()[0]));t=dict(labels=target,valid=np.ones_like(target,bool),cap=True,eyes=True)
        result=dict(angles=angles)
        for name,rich in [('silhouette',False),('structure',True)]:
            score=costs(bank,t,rich);idx=int(score.argmin());error=float(Rotation.from_matrix(ROTATIONS[idx]@truth[17].T).magnitude()*180/np.pi)
            result[name]=dict(index=idx,angles=ANGLES[idx].tolist(),error_deg=error,score=float(score[idx]))
        control.append(result);images.append(np.concatenate([paint(target),paint(bank[result['silhouette']['index']]),paint(bank[result['structure']['index']])],1))
    old.save(OUT/'controls.json',control);cv2.imwrite(str(OUT/'controls-mask-sheet.png'),cv2.cvtColor(np.concatenate(images),cv2.COLOR_RGB2BGR))
    a=np.median([x['silhouette']['error_deg']for x in control]);b=np.median([x['structure']['error_deg']for x in control]);print('control median degrees',a,b,flush=True)
    assert b<=25 and b<=a,'Structural recovery control failed; stop before real sequence'
    targets=source_targets();base=np.load(BASE);Gs=base['R'];Ps=base['position'];banks=[]
    for f in FRAMES:
        start=time.monotonic();bank=rr.bank(Gs[f],Ps[f]);banks.append(bank)
        np.save(OUT/f'bank-{f}.npy',bank);print('bank',f,round(time.monotonic()-start,2),flush=True)
    # All transition rotations are global, so the prior does not inherit baseline twists.
    rel=np.einsum('iab,jcb->ijac',ROTATIONS,ROTATIONS);ang=np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1)/2,-1,1))
    def endpoint(R):return Rotation.from_matrix(ROTATIONS@R.T).magnitude()
    chosen={}
    for name,rich in [('silhouette',False),('structure',True)]:
        unary=np.stack([costs(bank,targets[f],rich)for f,bank in zip(FRAMES,banks)])
        dp=unary[0]+.02*(endpoint(Gs[38,17])/.5)**2;backs=[]
        for i in range(1,len(FRAMES)):
            matrix=dp[:,None]+.02*(ang/.5)**2*7/(FRAMES[i]-FRAMES[i-1]);back=matrix.argmin(0);dp=matrix[back,np.arange(len(ROTATIONS))]+unary[i];backs.append(back)
        dp+=.02*(endpoint(Gs[68,17])/.5)**2*7/4;index=int(dp.argmin());ids=[index]
        for back in backs[::-1]:index=int(back[index]);ids.append(index)
        ids=ids[::-1];global_knots=np.stack([Gs[38,17],*[ROTATIONS[i]for i in ids],Gs[68,17]])
        local=base['local'].copy()
        for f in range(39,68):
            i=np.searchsorted(KNOTS,f,side='right')-1;u=(f-KNOTS[i])/(KNOTS[i+1]-KNOTS[i]);u=u*u*(3-2*u)
            rot=Slerp([0,1],Rotation.from_matrix(global_knots[i:i+2]))([u]).as_matrix()[0]
            local[f,17]=Gs[f,16].T@rot
        with torch.no_grad():g,p,pts,_=m.evaluate(torch.tensor(local),torch.tensor(Ps[:,0]))
        env=np.zeros(120);env[39:68]=1
        np.savez_compressed(OUT/(name+'.npz'),local=local,R=g.numpy(),position=p.numpy(),points=pts.numpy(),fps=24,envelope=env)
        chosen[name]=dict(indices=ids,angles=ANGLES[ids].tolist(),selected_unary=unary[np.arange(5),ids].tolist(),total_cost=float(dp.min()))
    old.save(OUT/'selection.json',chosen);np.save(OUT/'triangle-labels.npy',rr.labels)
    print(chosen,flush=True)

if __name__=='__main__':prepare()if sys.argv[1]=='prepare'else run()
