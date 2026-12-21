"""Coverage, raw camera/pose stability, source masks and body-keypoint review."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/sam_body4d/human-fall'


def stats(x):return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))


def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=['human-fall','human-fall-camera','human-roll','human-jump-turn','human-suite-walk','human-suite-run','human-suite-jump','human-suite-use'],default='human-fall');args=parser.parse_args()
    OUT=ROOT/'experiments/out/sam_body4d'/args.case
    meta=json.loads((OUT/'input.json').read_text());fps=meta['fps'];T=meta['frames']
    folder=OUT/'output';files=sorted((folder/'raw/1').glob('*.npz'));assert len(files)==T
    raw=[dict(np.load(f)) for f in files]
    assert all(np.isfinite(v).all() for r in raw for v in r.values())
    K=np.stack([r['pred_keypoints_3d'] for r in raw]);C=np.stack([r['pred_cam_t'] for r in raw]);F=np.array([r['focal_length'] for r in raw])
    hips=K[:,[9,10]].mean(1);relative=K-hips[:,None,:]
    torso=K[:,[5,6]].mean(1)-hips
    tilt=np.degrees(np.arctan2(np.linalg.norm(torso[:,[0,2]],axis=-1),-torso[:,1]))
    joint_step=np.linalg.norm(np.diff(relative,axis=0),axis=-1)
    camera_step=np.linalg.norm(np.diff(C,axis=0),axis=-1)
    ending=np.linalg.norm(relative[-int(fps):]-relative[-int(fps)],axis=-1)
    calls=json.loads((folder/'completion-calls.json').read_text()) if (folder/'completion-calls.json').exists() else []
    phases={'opening':[0,12],'step':[12,36],'reach_fall':[36,62],'catch_settle':[62,96],'ending':[120,144]}
    if args.case=='human-roll':phases={'crouch_preparation':[0,40],'forward_inversion':[40,60],'back_to_seated':[60,80],'squat_recovery':[80,105],'stand':[105,120],'ending':[120,T]}
    if args.case=='human-jump-turn':phases={'opening':[0,40],'first_preparation':[40,62],'first_flight':[62,75],'second_preparation':[75,81],'second_flight':[81,100],'landing_settle':[100,125],'ending':[125,T]}
    if args.case.startswith('human-suite-'):phases=json.loads((OUT/'source-review.json').read_text())['phases']
    report=dict(frames=T,fps=fps,finite=True,phases={n:dict(frame_interval=v,torso_from_camera_up_degrees=stats(tilt[slice(*v)])) for n,v in phases.items()},root_relative_joint_step=stats(joint_step),predicted_camera_translation_step=stats(camera_step),largest_camera_step_destination_frame=int(np.argmax(camera_step)+1),focal_pixels=dict(min=float(F.min()),max=float(F.max())),last_second_root_relative_displacement=stats(ending),last_second_camera_span=np.ptp(C[-int(fps):],axis=0).tolist(),shape_range_max=float(np.ptp(np.stack([r['shape_params'] for r in raw]),axis=0).max()),scale_range_max=float(np.ptp(np.stack([r['scale_params'] for r in raw]),axis=0).max()),actual_completion_calls={name:sum(r['stage']==name for r in calls) for name in ['amodal_segmentation','rgb_completion']},limits='Camera-space estimates, not calibrated gravity/root travel or 3D accuracy. Prompted level camera is a prior. Source phase intervals are agent annotations, not automatic contact detection. No target skin/transfer.')
    save=lambda p,x:p.write_text(json.dumps(x,indent=2)+'\n')
    if args.case in ['human-roll','human-jump-turn','human-suite-walk','human-suite-run','human-suite-jump','human-suite-use']:
        body_ids=np.array([0,3,4,5,6,7,8,9,10,11,12,13,14,41,62,69])
        body_steps=joint_step[:,body_ids]
        worst=np.unravel_index(np.argmax(body_steps),body_steps.shape)
        direction=torso/np.maximum(np.linalg.norm(torso,axis=1,keepdims=True),1e-10)
        turn=np.degrees(np.arccos(np.clip((direction[1:]*direction[:-1]).sum(-1),-1,1)))
        report['largest_body_step']=dict(destination_frame=int(worst[0]+1),keypoint=int(body_ids[worst[1]]),distance=float(body_steps[worst]))
        report['torso_axis_frame_change_degrees']=stats(turn)
        report['largest_torso_change_destination_frame']=int(np.argmax(turn)+1)
    save(OUT/'measurements.json',report)
    focal=F.reshape(-1)
    batch_size=json.loads((folder/'started.json').read_text())['batch_size']
    boundaries=list(range(batch_size,T,batch_size))
    save(OUT/'batch-boundary-audit.json',dict(
        focal_change_frames=(np.flatnonzero(np.abs(np.diff(focal))>0.001)+1).tolist(),
        boundaries=[dict(frame=i,focal_before=float(focal[i-1]),focal_after=float(focal[i]),
            translation_delta=(C[i]-C[i-1]).tolist(),translation_step=float(camera_step[i-1]),
            max_root_relative_joint_step=float(joint_step[i-1].max())) for i in boundaries],
        limits='Batch-boundary measurements alone do not establish causation or world-space accuracy; consult the case protocol and matched before/after evidence.'))
    chosen=[0,24,44,56,62,68,80,96,120,143]
    if args.case=='human-roll':chosen=[0,32,43,48,52,56,64,72,84,108,120,T-1]
    if args.case=='human-jump-turn':chosen=np.linspace(0,T-1,12).round().astype(int).tolist()
    if args.case.startswith('human-suite-'):chosen=np.linspace(0,T-1,12).round().astype(int).tolist()
    sheet=Image.new('RGB',(1280,len(chosen)*202),(240,242,245));draw=ImageDraw.Draw(sheet)
    links=[(5,6),(5,7),(7,62),(6,8),(8,41),(5,9),(6,10),(9,10),(9,11),(11,13),(10,12),(12,14)]
    for row,i in enumerate(chosen):
        source=cv2.imread(str(OUT/'source-frames'/f'{i:04d}.jpg'));mask=cv2.imread(str(folder/'masks'/f'{i:08d}.png'),0)>0
        overlay=source.copy();overlay[mask]=(.65*overlay[mask]+.35*np.array([80,230,70])).astype(np.uint8)
        kp=raw[i]['pred_keypoints_2d']
        projected=source.copy()
        for a,b in links:cv2.line(projected,tuple(np.round(kp[a]).astype(int)),tuple(np.round(kp[b]).astype(int)),(0,180,255),3)
        for j in [5,6,7,8,9,10,11,12,13,14,62,41]:cv2.circle(projected,tuple(np.round(kp[j]).astype(int)),5,(0,30,255),-1)
        for col,(im,title) in enumerate([(source,'Source'),(overlay,'SAM mask'),(projected,'SAM projected joints')]):
            image=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize((426,180));sheet.paste(image,(col*426,row*202));draw.text((col*426+5,row*202+182),f'{title} | {i/fps:.2f}s',fill='black')
    sheet.save(OUT/'mask-joint-review.jpg',quality=95)
    save(OUT/'measurement-provenance.json',dict(source_sha256=meta['sha256'],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sample_frames=chosen))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
