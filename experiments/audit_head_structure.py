"""Independent raster checks and same-objective comparisons for the saved trial."""
import ctypes,json
from PIL import Image,ImageDraw
from salvage_head_structure import *

def run():
    rr=Renderer();audit={}
    for name,path,f in [('neutral',BASE,0),('landing',OUT/'structure.npz',53)]:
        z=np.load(path);cpu=rr.render(rr.vertices(z['R'][f],z['position'][f]),False)
        im=cv2.cvtColor(cv2.imread(str(OUT/f'semantic-blender-{name}.png')),cv2.COLOR_BGR2RGB)
        bl=np.where(im.max(2)>100,im.argmax(2)+1,0).astype(np.uint8);row={}
        for i in [1,2,3]:
            union=int(((cpu==i)|(bl==i)).sum());intersection=int(((cpu==i)&(bl==i)).sum())
            row[str(i)]=dict(cpu_pixels=int((cpu==i).sum()),blender_pixels=int((bl==i).sum()),iou=intersection/union if union else None)
            if i in [1,2]:assert row[str(i)]['iou']>.95,'Face/cap depth raster differs from Blender'
        audit[name]=row
        cv2.imwrite(str(OUT/f'semantic-cpu-{name}.png'),cv2.cvtColor(paint(cpu),cv2.COLOR_RGB2BGR))
    v=np.array([[1.,1.,2.],[7.,1.,2.],[1.,7.,2.],[1.,1.,1.],[7.,1.,1.],[1.,7.,1.]],dtype=np.float64)
    faces=np.array([[0,1,2],[3,4,5]],np.int32);labels=np.array([1,2],np.int32)
    for order in [np.array([0,1]),np.array([1,0])]:
        ff=np.ascontiguousarray(faces[order]);ll=np.ascontiguousarray(labels[order]);out=np.zeros((9,9),np.uint8)
        rr.call(v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),ff.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),ll.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),2,9,9,out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
        assert out[2,2]==2
    audit['occlusion_order_check']=True;old.save(OUT/'raster-validation.json',audit)
    targets=source_targets();scores={};rows=[]
    for name,path in [('baseline',BASE),('previous_features',previous.OUT/'features.npz'),('silhouette',OUT/'silhouette.npz'),('structure',OUT/'structure.npz')]:
        z=np.load(path);masks=np.stack([rr.render(rr.vertices(z['R'][f],z['position'][f]))for f in FRAMES])
        errors=[float(costs(masks[i:i+1],targets[f],True)[0])for i,f in enumerate(FRAMES)]
        scores[name]=dict(mean=float(np.mean(errors)),frames=dict(zip(map(str,FRAMES),errors)))
        rows.append((name,[paint(a)for a in masks]))
    sources=[]
    for f in FRAMES:
        im=paint(targets[f]['labels'])
        if not targets[f]['cap']:im[targets[f]['labels']>0]=[145,145,155]
        sources.append(im)
    rows.insert(0,('Source: gray = cap/face unknown',sources))
    sheet=Image.new('RGB',(760,5*160+30),'white');draw=ImageDraw.Draw(sheet)
    for i,f in enumerate(FRAMES):draw.text((i*152+6,6),f'Frame {f}',fill='black')
    for j,(name,images)in enumerate(rows):
        draw.text((6,30+j*160),name,fill='black')
        for i,im in enumerate(images):sheet.paste(Image.fromarray(im),(i*152,52+j*160))
    sheet.save(OUT/'structure-comparison.png');old.save(OUT/'structural-scores.json',scores)
    placement={}
    for f in [53,60]:
        rgb=cv2.cvtColor(cv2.imread(str(previous.OUT/f'source-{f:03d}.png')),cv2.COLOR_BGR2RGB);_,m=components(rgb,'head');y,x=np.where(m[0]);sc=np.array([(x.min()+x.max())/2,(y.min()+y.max())/2]);se=np.array([x.max()-x.min(),y.max()-y.min()]);row=dict(source_center=sc.tolist(),source_extent=se.tolist())
        for name,path in [('baseline',BASE),('structure',OUT/'structure.npz')]:
            z=np.load(path);mask=rr.render(rr.vertices(z['R'][f],z['position'][f]),False);y,x=np.where(mask>0);center=np.array([x.min()+x.max(),y.min()+y.max()]);extent=np.array([2*(x.max()-x.min()),2*(y.max()-y.min())]);row[name]=dict(center=center.tolist(),extent=extent.tolist(),center_error=float(np.linalg.norm(center-sc)))
        placement[f]=row
    old.save(OUT/'placement-diagnostic.json',placement)
    print('Depth order passed; face/cap IoU > .95 versus Blender; same-objective metrics saved.')

if __name__=='__main__':run()
