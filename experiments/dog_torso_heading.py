"""Torso-only local-feature heading trial, with explicit abstention and no filling gaps."""
from pathlib import Path
import json,hashlib,argparse
import cv2,numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/dog_torso_heading'
MODEL=ROOT/'experiments/out/dog_actionmesh_turn_hop'
BANK=ROOT/'experiments/out/dog_actionmesh_heading_tracker/fine'
CASES={'control':ROOT/'experiments/out/dog_actionmesh_rotation_control/combined/input','ai':MODEL/'input'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,v):(OUT/name).write_text(json.dumps(v,indent=2)+'\n')

def normalize(path,mask=None):
    a=cv2.imread(str(path),cv2.IMREAD_UNCHANGED);assert a.shape[2]==4
    yy,xx=np.where(a[:,:,3]>127);x0,x1=xx.min(),xx.max()+1;y0,y1=yy.min(),yy.max()+1
    crop=a[y0:y1,x0:x1];h,w=crop.shape[:2];sc=320/max(h,w);size=(round(w*sc),round(h*sc))
    b=cv2.resize(crop,size,interpolation=cv2.INTER_AREA);x=(384-size[0])//2;y=(384-size[1])//2
    canvas=np.zeros((384,384,4),np.uint8);canvas[y:y+size[1],x:x+size[0]]=b
    rgb=canvas[:,:,:3].astype(float);alpha=canvas[:,:,3:4]/255;rgb=(rgb*alpha+128*(1-alpha)).astype(np.uint8)
    result=None
    if mask is not None:
        m=cv2.imread(str(mask),cv2.IMREAD_UNCHANGED)[:,:,:3].max(2)>180
        m=cv2.resize(m[y0:y1,x0:x1].astype(np.uint8)*255,size,interpolation=cv2.INTER_NEAREST)
        result=np.zeros((384,384),np.uint8);result[y:y+size[1],x:x+size[0]]=m
    return rgb,canvas[:,:,3],result

def prepare():
    OUT.mkdir(exist_ok=False)
    inputs=[p for folder in CASES.values() for p in sorted(folder.glob('*.png'))]
    old=ROOT/'experiments/out/dog_ai_hop_heading'
    inputs += [MODEL/'original-generated.glb',MODEL/'skeletal/rig_data.npz',MODEL/'model-preflight.json',MODEL/'raw-motion-review.json',MODEL/'output/deformations_vertices.npy',old/'heading.json',ROOT/'experiments/out/dog_actionmesh_heading_tracker/heading.json',BANK/'manifest.json']+list(BANK.glob('*.png'))
    write('protocol.json',dict(hypothesis='Correspondences on torso-only template regions can distinguish body heading despite independent head/limb motion; abstain when support is insufficient or ambiguous.',
        path='Novel-motion image heading diagnostic, original beagle and existing AI hop',
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        template_region='Faces whose mean summed cached pelvis/spine/chest skin weight exceeds 0.6; other geometry remains an occluder. This is an approximate anatomical region, visually audited.',
        detector=dict(nfeatures=1500,contrastThreshold=.006,edgeThreshold=12,sigma=1.2),
        matching=dict(lowe_ratio=.8,mutual_best=True,min_inliers=6,min_inlier_ratio=.6,min_spatial_span_each_axis=.35,ransac_threshold_px=4,max_rmse_px=3,max_image_rotation_degrees=35,scale_range=[.45,2.2],max_torso_color_mae=.18),
        ambiguity='Among candidates passing every gate, reject if any heading at least 30 degrees from best is within 2 inliers of best. Ranking: inliers, then reprojection RMSE, then torso color MAE.',
        temporal='No smoothing, turn schedule or interpolation. Rejected frames carry null heading. Render proxy only when accepted.',
        camera='Reuse opening-only 10-degree estimated elevation; full-circle 2-degree template bank, not true camera or motion angles.',
        budget='One region construction, one matcher on all 31 control and 31 AI frames; no tuning after results. Local only.',
        evaluation='Freeze estimates before opening control truth. Report coverage, error on accepted frames, wrong-facing acceptance, and gaps. Missing frames fail complete-track qualification.',
        assumptions=['Torso locally near rigid; image similarity can absorb translation, scale and moderate in-plane pitch','Source torso appearance has repeatable local features','Template torso identity derives from cached binding'],
        limitations=['A source match may land on a visually similar head/leg region; template exclusion alone is not source semantic verification','No head/limb motion or body pitch is reconstructed','Numerical gates are predeclared experimental thresholds, not calibrated probabilities','Sparse frontal torso or strong occlusion may be unobservable'],
        representation='Heading observations only; no recovery repair, rig or game asset',
        services='Existing masks, original model and cached SkinTokens weights reused; no new video, GPU inference or TypeSafe API',
        scripts={Path(__file__).name:sha(__file__)}))

def features(rgb,mask):
    sift=cv2.SIFT_create(nfeatures=1500,contrastThreshold=.006,edgeThreshold=12,sigma=1.2)
    # Detect on the full image, then select torso centers. A descriptor still has
    # a finite support patch, so region-boundary contamination remains a limitation.
    kp,desc=sift.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),mask)
    if desc is None:return np.empty((0,2),np.float32),np.empty((0,128),np.float32)
    return np.array([k.pt for k in kp],np.float32),desc

def candidate(src,template,matcher):
    rgb,alpha,sp,sd=src;trgb,ta,mask,tp,td=template
    if min(len(sd),len(td))<6:return dict(valid=False,reason='too_few_features',source_features=len(sd),template_features=len(td))
    matches=matcher.knnMatch(td,sd,k=2);rev=matcher.match(sd,td)
    good=[m for m,n in matches if m.distance<.8*n.distance and rev[m.trainIdx].trainIdx==m.queryIdx]
    # Multiple SIFT orientations/scales at one pixel are not independent evidence.
    unique=[];seen_t=set();seen_s=set()
    for m in sorted(good,key=lambda m:m.distance):
        qt=tuple(np.rint(tp[m.queryIdx]/2).astype(int));qs=tuple(np.rint(sp[m.trainIdx]/2).astype(int))
        if qt in seen_t or qs in seen_s:continue
        seen_t.add(qt);seen_s.add(qs);unique.append(m)
    good=unique
    if len(good)<6:return dict(valid=False,reason='too_few_matches',matches=len(good))
    a=np.float32([tp[m.queryIdx] for m in good]);b=np.float32([sp[m.trainIdx] for m in good])
    cv2.setRNGSeed(42)
    M,inlier=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=4,maxIters=2000,confidence=.99,refineIters=10)
    if M is None:return dict(valid=False,reason='no_geometric_fit',matches=len(good))
    keep=inlier.ravel().astype(bool);n=int(keep.sum());ratio=n/len(good)
    err=np.linalg.norm(a@M[:,:2].T+M[:,2]-b,axis=1);rmse=float(np.sqrt(np.mean(err[keep]**2)))
    yy,xx=np.where(mask>127);span=np.ptp(a[keep],axis=0)/np.array([np.ptp(xx),np.ptp(yy)])
    scale=float(np.linalg.norm(M[:,0]));angle=float(np.rad2deg(np.arctan2(M[1,0],M[0,0])))
    warped=cv2.warpAffine(trgb,M,(384,384));wm=cv2.warpAffine(mask,M,(384,384))>127
    # Penalize torso projected onto source background; do not silently crop it out.
    photo=float(np.mean(abs(warped[wm].astype(float)-rgb[wm].astype(float)))/255) if wm.any() else 1.
    coverage=float(np.mean(alpha[wm]>127)) if wm.any() else 0.
    reasons=[]
    if n<6:reasons.append('too_few_inliers')
    if ratio<.6:reasons.append('outlier_fraction')
    if min(span)<.35:reasons.append('clustered_matches')
    if rmse>3:reasons.append('reprojection')
    if not .45<=scale<=2.2 or abs(angle)>35:reasons.append('image_transform')
    if photo>.18:reasons.append('torso_appearance')
    return dict(valid=not reasons,reason=','.join(reasons) or 'passed',matches=len(good),inliers=n,inlier_ratio=ratio,rmse=rmse,span=span.tolist(),scale=scale,image_angle=angle,photo_mae=photo,foreground_coverage=coverage,
        affine=M.tolist(),template_points=a[keep].tolist(),source_points=b[keep].tolist())

def run():
    assert not (OUT/'ai-heading.json').exists(),'Preserve first bounded run'
    protocol=json.loads((OUT/'protocol.json').read_text())
    for p,h in protocol['input_hashes'].items():assert sha(ROOT/p)==h,p
    bank=json.loads((BANK/'manifest.json').read_text());templates=[]
    for b in bank:
        rgb,alpha,mask=normalize(BANK/b['file'],OUT/'torso-masks'/b['file'])
        kp,desc=features(rgb,mask);templates.append((rgb,alpha,mask,kp,desc))
    write('feature-counts.json',dict(templates=[dict(yaw=b['yaw_degrees'],features=len(t[3]),torso_pixels=int((t[2]>127).sum())) for b,t in zip(bank,templates)]))
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    for name,folder in CASES.items():
        rows=[];audit=[]
        for i,path in enumerate(sorted(folder.glob('*.png'))):
            rgb,alpha,_=normalize(path);kp,desc=features(rgb,(alpha>127).astype(np.uint8)*255);src=(rgb,alpha,kp,desc)
            cs=[dict(index=k,yaw=b['yaw_degrees'],**candidate(src,t,matcher)) for k,(b,t) in enumerate(zip(bank,templates))]
            valid=sorted([c for c in cs if c['valid']],key=lambda c:(-c['inliers'],c['rmse'],c['photo_mae']))
            best=valid[0] if valid else None;accepted=False;reason='no_geometrically_supported_match'
            if best:
                alternate=[c for c in valid if abs((c['yaw']-best['yaw']+180)%360-180)>=30 and c['inliers']>=best['inliers']-2]
                accepted=not alternate;reason='accepted_experimental_observation' if accepted else 'ambiguous_heading'
            rows.append(dict(frame=i,seconds=i/6,accepted=accepted,absolute_yaw_degrees=best['yaw'] if accepted else None,reason=reason,source_features=len(kp),best_candidate=best,valid_candidates=len(valid)))
            audit.append(cs)
        write(name+'-heading.json',dict(rows=rows,accepted_frames=[r['frame'] for r in rows if r['accepted']],missing_frames=[r['frame'] for r in rows if not r['accepted']],no_gap_fill=True,ground_truth_used=False))
        write(name+'-candidate-audit.json',audit)
        print(name,'accepted',[r['frame'] for r in rows if r['accepted']],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);a=p.parse_args();globals()[a.stage]()
