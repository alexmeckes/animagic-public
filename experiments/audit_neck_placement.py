"""Placement/shape regressions and exact crown reachability with frozen facing."""
import sys,json
from pathlib import Path
import numpy as np,torch,cv2
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
from salvage_neck_placement import ROOT,OUT,BASE,old,face,FRAMES
from salvage_head_structure import Renderer,canonical,costs,OUT as PRIOR,paint

def targets():
    result={}
    for f in FRAMES:
        rgb=cv2.cvtColor(cv2.imread(str(PRIOR/f'source-labels-{f}.png')),cv2.COLOR_BGR2RGB);labels=np.zeros(rgb.shape[:2],np.uint8)
        for i,color in enumerate([[235,235,235],[244,170,120],[40,160,180],[255,255,255]]):labels[np.all(rgb==color,axis=-1)]=i
        valid=np.ones_like(labels);yy=np.indices(labels.shape)[0]
        if f in [45,64]:valid[(labels>0)&(abs(yy-(278 if f==45 else 343))<10)]=0
        norm,box=canonical(labels);nv,_=canonical(valid,box);nv[norm==0]=1
        result[f]=dict(labels=norm,valid=nv.astype(bool),cap=f in [45,64],eyes=f==64)
    return result

def reachability(rr):
    m=rr.model;r=rr.rig;z=np.load(BASE)
    with torch.no_grad():G,P,pts,_=m.evaluate(torch.tensor(z['local']),torch.tensor(z['position'][:,0]))
    ids=m.groups['crown'];w=r.weights[ids].mean(0);assert w[16]==0,'Crown depends on neck rotation as well as head translation'
    radius=float(w[17]*np.linalg.norm(r.heads[17]-r.heads[16]));point=pts.numpy()[:,m.point_names.index('crown')]
    labels=[x for x in json.loads((old.OUT/'annotations.json').read_text())['labels']if x['point']=='crown'and x['frame']in [45,53,60]]
    rows=[]
    for label in labels:
        f=label['frame'];center=point[f]-w[17]*(z['position'][f,17]-z['position'][f,16])
        c=center@rr.cam.R_wc.T+rr.cam.t_wc;axis=c/np.linalg.norm(c);rho=np.arcsin(radius/np.linalg.norm(c))
        u,v=label['uv'];ray=np.array([(u-rr.cam.cx)/rr.cam.f_px,-(v-rr.cam.cy)/rr.cam.f_px,-1.]);ray/=np.linalg.norm(ray)
        inside=np.dot(ray,axis)>=np.cos(rho)
        e=np.cross(axis,[0.,1.,0.]);e/=np.linalg.norm(e);q=np.cross(axis,e)
        def objective(phi):
            ray2=np.cos(rho)*axis+np.sin(rho)*(np.cos(phi)*e+np.sin(phi)*q)
            uv=np.array([rr.cam.cx+rr.cam.f_px*ray2[0]/(-ray2[2]),rr.cam.cy-rr.cam.f_px*ray2[1]/(-ray2[2])])
            return float(np.sum((uv-label['uv'])**2))
        phi=np.linspace(0,2*np.pi,720,endpoint=False);values=np.array([objective(a)for a in phi]);k=int(values.argmin());step=2*np.pi/720
        result=minimize_scalar(objective,bounds=(phi[k]-step,phi[k]+step),method='bounded')
        minimum=0. if inside else float(np.sqrt(result.fun))
        rows.append(dict(frame=f,split=label['split'],sigma_px=label['sigma_px'],crown_target=label['uv'],minimum_error_any_neck_rotation_px=minimum,
            reachable=bool(inside),sphere_radius=radius))
    # Stronger correspondence-free necessary bounds for the fitting objective.
    # Each vertex is C_n + R_neck q_n. Independently allowing each vertex every
    # sphere direction enlarges the feasible set, giving conservative bounds.
    head_ids=np.flatnonzero(r.weights.argmax(1)==17);weights=r.weights[head_ids]
    coeff=weights[:,:,None]*(r.verts_arm[head_ids,None]-r.heads[None])
    q=coeff[:,16]+weights[:,17,None]*(r.heads[17]-r.heads[16]);radius=np.linalg.norm(q,axis=-1)
    from salvage_h3_region_fit import components
    boxes=[]
    for f in sorted(set(FRAMES+[60])):
        verts=np.einsum('jab,njb->na',z['R'][f],coeff)+weights@z['position'][f]
        centers=verts-q@z['R'][f,16].T;camera=centers@rr.cam.R_wc.T+rr.cam.t_wc;depth=-camera[:,2]
        assert np.all(depth>radius)
        intervals=[]
        for axis,sign,principal in [(0,1,rr.cam.cx),(1,-1,rr.cam.cy)]:
            a=camera[:,axis]*sign;span=radius*np.sqrt(a*a+depth*depth-radius*radius)
            lo=(a*depth-span)/(depth*depth-radius*radius)*rr.cam.f_px+principal
            hi=(a*depth+span)/(depth*depth-radius*radius)*rr.cam.f_px+principal
            intervals.append([(lo.min()+lo.max())/2,(hi.min()+hi.max())/2])
        intervals=np.array(intervals)
        # Numerical sanity check of the conservative interval derivation, not
        # an optimizer or a candidate-selection sweep.
        for R in Rotation.random(128,random_state=53).as_matrix():
            sample=centers+q@R.T
            uv=rr.model.project(torch.tensor(sample)).numpy()
            midpoint=(uv.min(0)+uv.max(0))/2
            assert np.all(midpoint>=intervals[:,0]-1e-8)and np.all(midpoint<=intervals[:,1]+1e-8)
        rgb=cv2.cvtColor(cv2.imread(str(face.OUT/f'source-{f:03d}.png')),cv2.COLOR_BGR2RGB);_,masks=components(rgb,'head');yy,xx=np.where(masks[0])
        target=np.array([(xx.min()+xx.max())/2,(yy.min()+yy.max())/2]);closest=np.clip(target,intervals[:,0],intervals[:,1])
        boxes.append(dict(frame=f,target_center=target.tolist(),relaxed_center_intervals=intervals.tolist(),
            center_error_lower_bound_px=float(np.linalg.norm(target-closest))))
    return dict(projected_head_bbox_bounds=boxes,interval_sanity_check='128 seeded unrestricted neck rotations per frame lie within the conservative center intervals.',
        scope='Conservative necessary bounds for the all-head-vertex projected bbox center used in fitting. Fixed camera, rig, neck base and head global orientation. Allows every neck direction and relaxes shared vertex rotation, so real feasible set is smaller. Visible-only silhouettes can change through occlusion; these are not universal bounds for arbitrary visibility changes or upper-body motion.',
        crown_proxy_diagnostic=rows,
        crown_caveat='The fixed material crown proxy need not remain the visible top of the cap during a bow. Its sphere calculation is exact for that proxy, but its image annotation correspondence is uncertain. Do not use crown error alone to declare source head placement impossible.')

def run():
    rr=Renderer();ts=targets();placement={};scores={}
    for name,path in [('curve',ROOT/'experiments/out/salvage_curve_fall/candidate.npz'),('facing',BASE),('placement',OUT/'placement.npz')]:
        z=np.load(path);errs=[];rows={}
        for f in sorted(set(FRAMES+[60])):
            mask=rr.render(rr.vertices(z['R'][f],z['position'][f]),False);y,x=np.where(mask>0);center=np.array([x.min()+x.max(),y.min()+y.max()])
            rgb=cv2.cvtColor(cv2.imread(str(face.OUT/f'source-{f:03d}.png')),cv2.COLOR_BGR2RGB)
            from salvage_h3_region_fit import components
            _,m=components(rgb,'head');sy,sx=np.where(m[0]);target=np.array([(sx.min()+sx.max())/2,(sy.min()+sy.max())/2])
            rows[f]=dict(center=center.tolist(),target_center=target.tolist(),center_error=float(np.linalg.norm(center-target)))
            if f in FRAMES:errs.append(float(costs(canonical(mask)[0][None],ts[f],True)[0]))
        placement[name]=dict(frames=rows,fit_mean_center_error=float(np.mean([rows[f]['center_error']for f in FRAMES])))
        scores[name]=dict(mean=float(np.mean(errs)),frame_scores=dict(zip(map(str,FRAMES),errs)))
    old.save(OUT/'placement-metrics.json',placement);old.save(OUT/'structural-scores.json',scores)
    bound=reachability(rr);old.save(OUT/'reachability.json',bound)
    sheet=Image.new('RGB',(1280,420),'white');draw=ImageDraw.Draw(sheet)
    for col,f in enumerate([53,60]):
        im=Image.open(face.OUT/f'source-{f:03d}.png').convert('RGB');d=ImageDraw.Draw(im)
        row=next(x for x in bound['projected_head_bbox_bounds']if x['frame']==f)
        xs,ys=row['relaxed_center_intervals'];d.rectangle((xs[0],ys[0],xs[1],ys[1]),outline='magenta',width=4)
        for xy,color in [(row['target_center'],'lime'),(placement['placement']['frames'][f]['center'],'orange')]:
            x,y=xy;d.ellipse((x-7,y-7,x+7,y+7),fill=color)
        sheet.paste(im.resize((640,360)),(col*640,30));draw.text((col*640+8,8),f'Frame {f} | minimum fit-center error {row["center_error_lower_bound_px"]:.1f}px',fill='black')
    draw.text((8,395),'Green: source center. Orange: fitted visible center. Magenta: generous projected center bound; fixed torso/facing.',fill='black')
    sheet.save(OUT/'reachability-overlay.jpg')
    print(json.dumps(dict(placement=placement,structure=scores,reachability=bound),indent=2))

if __name__=='__main__':run()
