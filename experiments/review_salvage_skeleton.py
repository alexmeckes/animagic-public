"""Synchronized source/pose review without a deforming character surface."""
import json
import argparse
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from animagic.camera import PinholeCamera
from animagic.rig import load_rig

BASE=Path('experiments/out/salvage_run_pilot');OUT=BASE/'skeleton_recovery'
FONT='/System/Library/Fonts/Supplemental/Arial.ttf'
COLORS={'L':(70,215,240),'R':(255,176,67),'body':(224,232,240)}


def points(rig,R,t):
    P=rig.heads[None]+t;names=rig.bone_names;ix={n:i for i,n in enumerate(names)}
    result={n:rig.arm_to_world(P[:,ix[n]]) for n in ['Hip','Spine01','Spine02']+
        [s+'_'+part for s in 'LR' for part in ['Thigh','Calf','Foot','Upperarm','ForearmRepair','HandRepair']]}
    for s in 'LR':
        foot=ix[s+'_Foot'];toe=ix[s+'_ToeBase']
        result[s+'_Toe']=rig.arm_to_world(P[:,foot]+np.einsum('tij,j->ti',R[:,foot],rig.tails[toe]-rig.heads[foot]))
        hand=ix[s+'_HandRepair']
        result[s+'_HandTip']=rig.arm_to_world(P[:,hand]+np.einsum('tij,j->ti',R[:,hand],(rig.tails[hand]-rig.heads[hand])*.6))
    head=ix['Head'];ids=rig.weights[:,head]>.5;center=np.mean(rig.verts_arm[ids],axis=0)
    result['Head']=rig.arm_to_world(P[:,head]+np.einsum('tij,j->ti',R[:,head],center-rig.heads[head]))
    return result


def draw_pose(frame,world,camera,time,overlay=False):
    image=frame.copy();draw=ImageDraw.Draw(image)
    p={n:camera.project(v[time:time+1])[0]*.5 for n,v in world.items()}
    links=[('Hip','Spine01','body'),('Spine01','Spine02','body'),('Spine02','Head','body')]
    for s in 'LR':
        links += [('Hip',s+'_Thigh',s),(s+'_Thigh',s+'_Calf',s),(s+'_Calf',s+'_Foot',s),(s+'_Foot',s+'_Toe',s),
                  ('Spine02',s+'_Upperarm',s),(s+'_Upperarm',s+'_ForearmRepair',s),
                  (s+'_ForearmRepair',s+'_HandRepair',s),(s+'_HandRepair',s+'_HandTip',s)]
    links.sort(key=lambda link:camera.to_camera((world[link[0]][time]+world[link[1]][time])[None]/2)[0,2])
    for a,b,side in links:
        color=COLORS[side];start,end=p[a],p[b]
        if not np.isfinite([*start,*end]).all():raise ValueError('Nonfinite skeleton projection')
        inferred=side=='R' and any(part in b for part in ['Upperarm','ForearmRepair','HandRepair','HandTip'])
        if inferred:
            length=np.linalg.norm(end-start);pieces=max(2,int(length/7))
            for k in range(0,pieces,2):
                u=start+(end-start)*k/pieces;v=start+(end-start)*min(k+1,pieces)/pieces
                draw.line([tuple(u),tuple(v)],fill=(5,12,19),width=9)
                draw.line([tuple(u),tuple(v)],fill=color,width=5)
        else:
            draw.line([tuple(start),tuple(end)],fill=(5,12,19),width=9)
            draw.line([tuple(start),tuple(end)],fill=color,width=5)
    for name,pixel in p.items():
        radius=8 if name=='Head' else 3
        color=COLORS[name[0]] if name[:2] in ['L_','R_'] else COLORS['body']
        draw.ellipse((pixel[0]-radius,pixel[1]-radius,pixel[0]+radius,pixel[1]+radius),fill=color,outline=(10,17,25),width=1)
    return image


def main(baseline=None,view='front'):
    OUT.mkdir(exist_ok=True)
    rig=load_rig('runs/salvage-pear/rig/rig_data.npz');new=np.load(OUT/'motion.npz')
    old=np.load(baseline or BASE/'conditioned_run_final/solve_24.npz');frames=new['source_frames']
    if 'source_frames' in old:
        lookup={int(f):i for i,f in enumerate(old['source_frames'])}
        indices=np.array([lookup[int(f)] for f in frames])
    else:indices=(frames-114)%28
    poses={'new':points(rig,new['R'],new['t']),'old':points(rig,old['R'][indices],old['t'][indices])}
    cameras=json.loads(Path('runs/salvage-pear/rig/turnaround/cameras.json').read_text())['cameras']
    source_cam=PinholeCamera.from_blender(cameras['side_high']);front_cam=PinholeCamera.from_blender(cameras[view])
    schedule=np.load(OUT/'running_schedule.npz') if (OUT/'running_schedule.npz').exists() else None
    suffix='' if view=='front' else '_'+view
    capture=cv2.VideoCapture(str(BASE/'reference.mp4'));capture.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]))
    font=ImageFont.truetype(FONT,19);small=ImageFont.truetype(FONT,15)
    command=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x864','-r','24','-i','-',
             '-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/('motion_review'+suffix+'.mp4'))]
    writer=subprocess.Popen(command,stdin=subprocess.PIPE)
    selected=[]
    for time,source_frame in enumerate(frames):
        ok,frame=capture.read()
        if not ok:raise ValueError('Missing source frame')
        source=Image.fromarray(cv2.cvtColor(cv2.resize(frame,(640,360)),cv2.COLOR_BGR2RGB))
        overlay=draw_pose(source,poses['new'],source_cam,time,overlay=True)
        blank=Image.new('RGB',(640,360),'#152431')
        ground=ImageDraw.Draw(blank)
        for a in np.arange(-.6,.61,.2):
            for line in [np.array([[a,-.6,0],[a,.6,0]]),np.array([[-.6,a,0],[.6,a,0]])]:
                projected=front_cam.project(line)*.5;ground.line([tuple(p) for p in projected],fill='#324a59',width=1)
        old_view=draw_pose(blank,poses['old'],front_cam,time)
        new_view=draw_pose(blank,poses['new'],front_cam,time)
        result=Image.new('RGB',(1280,864),'#101923');draw=ImageDraw.Draw(result)
        before='Previous skeleton' if baseline else 'Rejected motion'
        after='Running prior' if schedule is not None else 'New motion-only fit'
        labels=['Saved source video', 'New skeleton / source camera', f'{before} / {view}',f'{after} / {view}']
        for i,(label,image) in enumerate(zip(labels,[source,overlay,old_view,new_view])):
            x=i%2*640;y=i//2*432
            draw.text((x+16,y+10),label,font=font,fill='white');result.paste(image,(x,y+40))
            footer=f'Source frame {source_frame} / {source_frame/24:.2f}s' if i==0 else 'Cyan: left   Amber: right   Dashed arm: inferred prior'
            if i==3 and schedule is not None:
                support=schedule['stance'][time]
                phase='left support' if support[0] else ('right support' if support[1] else 'flight')
                footer=f'Inferred phase: {phase}   |   Dashed arm: inferred'
            draw.text((x+16,y+405),footer,font=small,fill='#b5c6d1')
        writer.stdin.write(result.tobytes())
        if source_frame in [114,119,124,129,134,139]:selected.append(result.resize((640,432)))
    writer.stdin.close()
    if writer.wait()!=0:raise RuntimeError('Video encoding failed')
    capture.release()
    sheet=Image.new('RGB',(1280,1296))
    for i,image in enumerate(selected):sheet.paste(image,(i%2*640,i//2*432))
    sheet.save(OUT/('motion_sheet'+suffix+'.png'))
    # Preserve the matched source excerpt independently for review.
    subprocess.run(['ffmpeg','-v','error','-y','-ss',str(frames[0]/24),'-i',str(BASE/'reference.mp4'),'-t',str(len(frames)/24),
                    '-an','-c:v','libx264','-crf','18',str(OUT/'source_excerpt.mp4')],check=True)
    print(OUT/('motion_review'+suffix+'.mp4'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--baseline',type=Path);parser.add_argument('--view',choices=['front','side','three_quarter'],default='front')
    args=parser.parse_args();OUT=args.out
    main(args.baseline,args.view)
