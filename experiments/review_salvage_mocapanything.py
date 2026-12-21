"""Render raw pose and rotation-FK separately, and verify diagnostic BVH roundtrip."""
from pathlib import Path
import sys,json,subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic import bvh as bvhlib
from animagic.stages.fit import build_bvh
OUT=ROOT/'experiments/out/salvage_mocapanything'


def main():
    rig=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz')
    z=np.load(OUT/'rig_input.npz'); pred=np.load(OUT/'converted.npz');protocol=json.loads((OUT/'protocol.json').read_text())
    fps=protocol['fps'];T=len(pred['R']);A=z['A']
    bvh=build_bvh(rig,pred['R'],pred['t'],fps);bvhlib.write(bvh,OUT/'diagnostic_root_relative.bvh')
    reread=bvhlib.load(OUT/'diagnostic_root_relative.bvh');bp,br=bvhlib.forward_kinematics(reread)
    order=[reread.index(n) for n in rig.bone_names]
    error=float(np.abs(bp[:,order]-(pred['world_fk']+rig.heads[0])).max())
    assert error<1e-5 and abs(reread.fps-fps)<1e-5 and reread.n_frames==T
    pose=pred['world_pose']@A.T;fk=pred['world_fk']@A.T
    a=np.deg2rad(60);oblique=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    side=fk@oblique.T
    allpts=np.concatenate([pose.reshape(-1,3),fk.reshape(-1,3),side.reshape(-1,3)])
    bound=max(float(abs(allpts[:,:2]).max()),.42)*1.13
    S=320;H=390;direc=OUT/'review_frames';direc.mkdir(exist_ok=True)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
    small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',14)
    def skeleton(points,title):
        im=Image.new('RGB',(S,H),(242,245,248));d=ImageDraw.Draw(im)
        d.text((12,9),title,font=font,fill=(20,30,45));d.text((12,34),'Root fixed | orange R, blue L',font=small,fill=(60,70,80))
        xy=points[:,:2]*np.array([1,-1])*(S*.44/bound)+[S/2,220]
        d.line((0,220,S,220),fill=(220,226,231));d.line((S/2,60,S/2,H),fill=(220,226,231))
        for j in np.argsort(points[:,2]):
            p=rig.parents[j]
            color=(217,115,25) if rig.bone_names[j].startswith('R_') else (38,129,200) if rig.bone_names[j].startswith('L_') else (75,84,99)
            if p>=0:d.line([tuple(xy[p]),tuple(xy[j])],fill=color,width=4)
            x,y=xy[j];d.ellipse((x-4,y-4,x+4,y+4),fill=color)
        return im
    for t in range(T):
        row=Image.new('RGB',(S*4,H),'white');d=ImageDraw.Draw(row)
        source=Image.open(OUT/'crops'/f'{t:04d}.png').resize((S,S))
        row.paste(source,(0,70));d.text((12,9),f'AI input  |  {t/fps:.2f}s',font=font,fill='black')
        d.text((12,34),'Same saved fall, subject crop',font=small,fill=(60,70,80))
        row.paste(skeleton(pose[t],'1. Predicted joint positions'),(S,0))
        row.paste(skeleton(fk[t],'2. Predicted rotations / FK'),(S*2,0))
        row.paste(skeleton(side[t],'Rotations / 60-degree view'),(S*3,0))
        row.save(direc/f'{t:04d}.png')
    subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(direc/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'comparison.mp4')],check=True)
    ids=[0,16,24,28,40,63];sheet=Image.new('RGB',(1280,H*len(ids)))
    for k,i in enumerate(ids):sheet.paste(Image.open(direc/f'{i:04d}.png'),(0,k*H))
    sheet.save(OUT/'comparison_sheet.jpg')
    parents=rig.parents[1:];restlength=np.linalg.norm(rig.heads[1:]-rig.heads[parents],axis=-1)
    rawlength=np.linalg.norm(pose[:,1:]-pose[:,parents],axis=-1)
    fklength=np.linalg.norm(fk[:,1:]-fk[:,parents],axis=-1)
    def torso_angle(p):
        v=p[:,17]-p[:,0]
        return np.rad2deg(np.arccos(np.clip(v[:,2]/np.linalg.norm(v,axis=-1),-1,1)))
    metrics=dict(bvh_roundtrip_max_abs_error=error,fps=reread.fps,frames=T,
        pose_bone_length_relative_error_median=float(np.median(abs(rawlength/restlength-1))),
        pose_bone_length_relative_error_p95=float(np.percentile(abs(rawlength/restlength-1),95)),
        fk_bone_length_max_abs_error=float(abs(fklength-restlength).max()),
        root_relative_fk_vs_pose_mean=float(np.linalg.norm(pose-fk,axis=-1).mean()),
        torso_angle_from_original_world_up_pose=torso_angle(pred['world_pose']).tolist(),
        torso_angle_from_original_world_up_fk=torso_angle(pred['world_fk']).tolist(),
        note='Angles and pose/FK disagreement are diagnostics, not ground-truth fidelity scores. Reference-frame axes calibrated; depth inferred.')
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps({k:v for k,v in metrics.items() if not isinstance(v,list)}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    OUT=parser.parse_args().out.resolve();main()
