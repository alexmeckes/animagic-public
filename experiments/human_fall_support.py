"""One frozen root-only temporal trial and an explicitly inferred support audit."""
from pathlib import Path
import argparse, hashlib, json, shutil, subprocess
import cv2
import numpy as np
from scipy.signal import savgol_filter
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/out/sam_body4d/human-fall-camera'
OUT=BASE.with_name('human-fall-root')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):(OUT/name).write_text(json.dumps(data,indent=2)+'\n')
def stats(x):return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))
def load():return [dict(np.load(f)) for f in sorted((BASE/'output/raw/1').glob('*.npz'))]

def build():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'output/raw').exists(),'Preserve previous candidate; no implicit sweep.'
    save('protocol.json',dict(date='2026-09-15',path='novel-motion video reconstruction; local post-recovery trial',target='Salvage, no transfer in this test',baseline_review_sha256=sha(BASE/'workflow-review.json'),source_sha256=sha(BASE/'input.mp4'),hypothesis='Five-frame quadratic Savitzky-Golay filtering of translation reduces common body jitter without modifying articulation.',held_fixed=['144 frames at 24 FPS','every native vertex and joint pose','one camera intrinsics','baseline review framing'],change='pred_cam_t filtered once with window 5, order 2, interpolation boundary mode; recompute 2D projections for consistency.',checks=dict(frame96_step_reduction_min=.30,root_step_max_must_not_increase=True,projected_joint_shift_p95_px_max=3.,projected_joint_shift_max_px_max=10.,translation_change_max_units=.03,contact_clearance_change_max_units=.01),limits=['No calibrated gravity or floor','Inferred support plane only, never used to correct pose/root','No new GPU, SkinTokens or retarget','No automatic repeat or parameter sweep']))
    raw=load();assert len(raw)==144
    C=np.stack([r['pred_cam_t'] for r in raw]);K=np.stack([r['pred_keypoints_3d'] for r in raw]);V=np.stack([r['pred_vertices']+r['pred_cam_t'] for r in raw]);W=K+C[:,None]
    filtered=savgol_filter(C,5,2,axis=0,mode='interp').astype(C.dtype);delta=filtered-C
    patches={}
    for name,frame,ids,rad in [('right_sole',0,[18,19,20],.065),('left_sole',0,[15,16,17],.065),('right_palm',64,[28,32,36,40,41],.05),('left_palm',64,[49,53,57,61,62],.05)]:
        dist=np.linalg.norm(V[frame,:,None]-W[frame,ids][None],axis=-1).min(1)
        idx=np.flatnonzero(dist<rad);idx=idx[V[frame,idx,1]>=np.quantile(V[frame,idx,1],.7)]
        assert len(idx)>20;patches[name]=idx
    # Fixed vertex patches; no per-frame point reselection to manufacture contact.
    P=np.concatenate([V[:12,patches[n]].mean(1) for n in ['right_sole','left_sole']]+[V[62:68,patches[n]].mean(1) for n in ['right_palm','left_palm']])
    coef=np.linalg.lstsq(np.column_stack([P[:,0],P[:,2],np.ones(len(P))]),P[:,1],rcond=None)[0]
    normal=np.array([coef[0],-1,coef[1]]);norm=np.linalg.norm(normal);normal/=norm;offset=coef[2]/norm
    save('inferred-ground.json',dict(camera_normal=normal.tolist(),offset=float(offset),degrees_from_camera_up=float(np.degrees(np.arccos(-normal[1]))),fit_residual=stats(abs(P@normal+offset)),calibration_frames=dict(sole=list(range(12)),palm=list(range(62,68))),patch_vertex_ids={n:v.tolist() for n,v in patches.items()},limits='Plane fitted to predicted surfaces with agent-observed support phases; not independent ground truth. Sole patches only valid as support in flat standing. Palm patch may roll/reposition. Feet lift in source settling and must not be pinned. Plane is diagnostic, not used for correction.'))
    heights={n:V[:,idx]@normal+offset for n,idx in patches.items()}
    support={}
    for name,a,b in [('right_palm',68,76),('left_palm',68,76),('right_palm',96,144)]:
        h=heights[name][a:b].mean(1);hn=h+delta[a:b]@normal
        support[f'{name}_{a}_{b}']=dict(before=stats(abs(h)),after=stats(abs(hn)),signed_mean_before=float(h.mean()),signed_mean_after=float(hn.mean()))
    # Toe landmarks are a separate diagnostic: soles roll upward during a toe support.
    support['right_toe_during_catch_62_68']=dict(keypoint_clearance=stats(abs(W[62:68,18]@normal+offset)),limits='Toe keypoint versus inferred plane; this residual can indicate pose or plane error, not proven penetration.')
    body_min=(V@normal+offset).min(1)
    before_step=np.linalg.norm(np.diff(C,axis=0),axis=-1);after_step=np.linalg.norm(np.diff(filtered,axis=0),axis=-1)
    before_acc=np.linalg.norm(np.diff(C,n=2,axis=0),axis=-1);after_acc=np.linalg.norm(np.diff(filtered,n=2,axis=0),axis=-1)
    folder=OUT/'output/raw/1';folder.mkdir(parents=True)
    shifts=[]
    for i,r in enumerate(raw):
        updated=dict(r);updated['pred_cam_t']=filtered[i]
        points=K[i]+filtered[i];old_points=K[i]+C[i]
        project=lambda q:q[:,:2]/q[:,2:]*float(r['focal_length'])+np.array([640,360])
        shifts.append(np.linalg.norm(project(points)-project(old_points),axis=-1))
        updated['pred_keypoints_2d']=project(points).astype(r['pred_keypoints_2d'].dtype)
        np.savez_compressed(folder/f'{i:08d}.npz',**updated)
    for name in ['input.mp4','input.json','source-review.json']:shutil.copy2(BASE/name,OUT/name)
    shutil.copy2(BASE/'output/faces.npy',OUT/'output/faces.npy')
    for name,target in [('source-frames',BASE/'source-frames'),('output/masks',BASE/'output/masks')]:
        path=OUT/name
        if not path.exists():path.symlink_to(target,target_is_directory=True)
    shifts=np.stack(shifts)
    # Image flow is evidence of source motion, not tracked 3D truth.
    images=[cv2.imread(str(BASE/'source-frames'/f'{i:04d}.jpg'),0) for i in [95,96]]
    flow=cv2.calcOpticalFlowFarneback(*images,None,.5,3,21,3,5,1.2,0)
    mask=cv2.imread(str(BASE/'output/masks/00000095.png'),0)>0
    residual=K[96]-K[95];residual-=np.median(residual,axis=0)
    checks=dict(frame96_step_reduction=bool(after_step[95]<=.7*before_step[95]),global_max_no_increase=bool(after_step.max()<=before_step.max()),projected_p95=bool(np.percentile(shifts,95)<=3),projected_max=bool(shifts.max()<=10),bounded_correction=bool(np.linalg.norm(delta,axis=-1).max()<=.03),contact_displacement=bool(abs(delta@normal).max()<=.01))
    save('metrics.json',dict(frames=144,fps=24,root_step=dict(before=stats(before_step),after=stats(after_step),frame96_before=float(before_step[95]),frame96_after=float(after_step[95])),root_second_difference=dict(before=stats(before_acc),after=stats(after_acc)),translation_change=stats(np.linalg.norm(delta,axis=-1)),projected_joint_shift_pixels=stats(shifts),support=support,body_min_height=dict(before=stats(abs(np.minimum(body_min,0))),after=stats(abs(np.minimum(body_min+delta@normal,0)))),source_flow_95_96_pixels=stats(np.linalg.norm(flow[mask],axis=-1)),body_articulation_95_96_after_common_translation=stats(np.linalg.norm(residual,axis=-1)),all_poses_preserved=True,checks=checks,numeric_candidate_pass=all(checks.values()),limits='Root-only candidate. Source flow and inferred-floor measurements are diagnostics, not actual 3D accuracy. Hand/foot pose errors cannot be removed by translation.'))
    save('root-series.json',dict(before=C.tolist(),after=filtered.tolist(),delta=delta.tolist()))
    print((OUT/'metrics.json').read_text())

def compare():
    from compare_human_fall_camera import silhouette_checks
    save('silhouette-comparison.json',silhouette_checks(BASE,OUT))
    font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
    folder=OUT/'comparison-frames';folder.mkdir(exist_ok=True)
    chosen=[0,48,62,64,72,95,96,143];sheet=Image.new('RGB',(1152,len(chosen)*480),'white')
    for i in range(144):
        frame=Image.new('RGB',(1536,640),'#202733');draw=ImageDraw.Draw(frame)
        for row,view in enumerate(['camera_side','orthogonal']):
            paths=[BASE/'source-frames'/f'{i:04d}.jpg',OUT/'before'/view/f'{i:04d}.png',OUT/'after'/view/f'{i:04d}.png']
            titles=[f'Source | {i/24:.2f}s',f'Before | {view.replace("_"," ")}',f'Root smoothing | {view.replace("_"," ")}']
            for col,(path,title) in enumerate(zip(paths,titles)):
                frame.paste(Image.open(path).resize((512,288),Image.Resampling.LANCZOS),(col*512,row*320+32));draw.text((col*512+8,row*320+5),title,font=font,fill='white')
            draw.text((520,row*320+293),'Floor is inferred; contacts are not calibrated',font=font,fill='#513d12')
        frame.save(folder/f'{i:04d}.png')
        if i in chosen:sheet.paste(frame.resize((1152,480),Image.Resampling.LANCZOS),(0,chosen.index(i)*480))
    sheet.save(OUT/'comparison.jpg',quality=94)
    subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(OUT/'comparison.mp4')],check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['build','compare']);a=p.parse_args()
    build() if a.stage=='build' else compare()
