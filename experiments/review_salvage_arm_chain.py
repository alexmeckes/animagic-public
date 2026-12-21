"""Four-view diagnostic preview; no deformation or animation export implied."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from experiments.salvage_fall_arm_chain import OUT, ANGLES, CHAR, video_path
from experiments.salvage_fall_anatomical import read_frames
from experiments.salvage_goofy_fall import dump, sha


def pixel(v):return tuple(np.clip(np.rint(v),-10000,10000).astype(int))


def panel(image,cam,z,t,view,rig,detail):
    im=image.copy();joints=z['joints'][t];points=cam.project(joints)
    s,e,w=[int(z[k]) for k in ['shoulder_id','elbow_id','wrist_id']]
    overlay=im.copy()
    for i,parent in enumerate(rig.parents):
        if parent>=0:cv2.line(overlay,pixel(points[parent]),pixel(points[i]),(120,120,120),2,cv2.LINE_AA)
    im=cv2.addWeighted(overlay,.65,im,.35,0)
    available=np.isfinite(z['hand_raw'][t]).all()
    if available:
        arm=cam.project(np.array([joints[s],z['elbow'][t],z['wrist'][t],z['hand'][t]]))
        for i in range(3):cv2.line(im,pixel(arm[i]),pixel(arm[i+1]),(0,155,255),3,cv2.LINE_AA)
        for p in arm:cv2.circle(im,pixel(p),4,(0,155,255),-1,cv2.LINE_AA)
        alternatives=cam.project(z['elbow_alternatives'][t])
        for p in alternatives:cv2.circle(im,pixel(p),2,(0,195,235),-1)
        raw=cam.project(z['hand_raw'][t,None])[0]
        cv2.drawMarker(im,pixel(raw),(215,60,220),cv2.MARKER_TILTED_CROSS,10,2)
    track=z['tracks'][view,t];valid=bool(z['observation_mask'][view,t])
    color=(60,210,50) if valid else (30,35,230)
    cv2.circle(im,pixel(track),8,color,2,cv2.LINE_AA)
    cv2.putText(im,'hand track',pixel(track+np.array([11,0])),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1,cv2.LINE_AA)
    cv2.rectangle(im,(0,0),(576,56),(26,25,24),-1)
    cv2.putText(im,f'+{ANGLES[view]} deg | source {z["source_times"][t]:.2f}s',(10,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    state='ARM HYPOTHESIS' if available else 'NO MULTIVIEW ARM ESTIMATE'
    cv2.putText(im,state,(10,45),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,180,255),1,cv2.LINE_AA)
    cv2.rectangle(im,(0,522),(576,576),(26,25,24),-1)
    cv2.putText(im,'Gray: prior body | Orange: inferred arm / elbow alternatives',(8,541),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(im,'Green/red: track check | Pink cross: triangulated hand',(8,560),cv2.FONT_HERSHEY_SIMPLEX,.44,(240,240,240),1,cv2.LINE_AA)
    return im


def main():
    z=np.load(OUT/'candidate.npz');rig=load_rig(CHAR/'rig/rig_data.npz')
    cam_data=json.loads((OUT/'cameras.json').read_text())
    cams=[]
    for a in ANGLES:
        data=cam_data[f'v{a}']['camera'];data['R_wc']=np.array(data['R_wc']);data['t_wc']=np.array(data['t_wc'])
        cams.append(PinholeCamera(**data))
    videos=[read_frames(video_path(i)) for i in range(4)]
    details=json.loads((OUT/'report.json').read_text())['frames_report']
    grids=[]
    for t in range(41):
        panels=[panel(videos[i][t],cams[i],z,t,i,rig,details[t]) for i in range(4)]
        grids.append(np.concatenate([np.concatenate(panels[:2],axis=1),np.concatenate(panels[2:],axis=1)],axis=0))
    # Preserve source clock: 41 sparse samples mapped to 120 frames / 24 FPS.
    mapping=np.abs(np.arange(120)[:,None]-z['source_indices'][None]).argmin(1)
    dest=OUT/'comparison.mp4';temporary=OUT/'comparison_raw.mp4'
    writer=cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*'mp4v'),24,(1152,1152));assert writer.isOpened()
    for t in mapping:writer.write(grids[t])
    writer.release()
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(temporary),'-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)
    temporary.unlink()
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(dest),'-vf','setpts=2*PTS','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'comparison_slow.mp4')],check=True)
    for t in [0,4,8,12,16,20,24,32,40]:cv2.imwrite(str(OUT/f'frame_{t:02d}.jpg'),grids[t])
    # All four views at action milestones, with overlay text still legible at native scale.
    for group,ts in [('early',[0,4,8,12]),('landing',[16,20,24,40])]:
        sheet=np.concatenate([np.concatenate([cv2.resize(panel(videos[i][t],cams[i],z,t,i,rig,details[t]),(384,384)) for i in range(4)],axis=1) for t in ts],axis=0)
        cv2.imwrite(str(OUT/f'{group}_sheet.jpg'),sheet)
    dump(OUT/'preview.json',dict(source_frame_map=mapping.tolist(),source_indices=z['source_indices'].tolist(),
                                fps=24,frames=120,duration=5,interpolation='nearest saved sample; no new motion',
                                hashes={str(p):sha(p) for p in [dest,OUT/'comparison_slow.mp4',OUT/'candidate.npz',OUT/'report.json']}))
    print(dest)


if __name__=='__main__':main()
