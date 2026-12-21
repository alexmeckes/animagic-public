"""Same-frame comparison of learned rotations and the fixed-length fit."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
BASE=ROOT/'experiments/out/salvage_mocapanything_corrected'
OUT=ROOT/'experiments/out/salvage_mocapanything_kinematic'


def main():
    rig=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz')
    inp=np.load(BASE/'rig_input.npz');old=np.load(BASE/'converted.npz');new=np.load(OUT/'motion.npz')
    A=inp['A'];target=old['world_pose']@A.T;baseline=old['world_fk']@A.T
    fitted=(new['position']-rig.heads[0])@A.T
    a=np.deg2rad(60);Q=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    side=fitted@Q.T;clouds=[target,baseline,fitted,side]
    bound=max(.42,max(abs(c[:,:,:2]).max() for c in clouds))*1.13
    S=280;H=350;font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',16)
    small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',13)
    titles=['Frozen recovered joints','Previous learned rotations','Kinematic fit','Fit / 60-degree view']
    if OUT.name=='direction_candidate':titles[2:]=['Direction-based candidate','Directions / 60-degree view']
    folder=OUT/'review_frames';folder.mkdir(exist_ok=True);fps=float(new['fps'])
    def panel(points,title,overlay=None):
        im=Image.new('RGB',(S,H),(241,245,249));d=ImageDraw.Draw(im)
        d.text((10,8),title,font=font,fill=(20,30,40));d.text((10,31),'Root fixed | orange R, blue L',font=small,fill=(70,80,90))
        def draw(pale,pts):
            xy=pts[:,:2]*[1,-1]*(S*.44/bound)+[S/2,197]
            for j in np.argsort(pts[:,2]):
                pa=rig.parents[j];name=rig.bone_names[j]
                c=(214,222,228) if pale else (219,118,28) if name.startswith('R_') else (41,130,190) if name.startswith('L_') else (73,83,96)
                if pa>=0:d.line([tuple(xy[pa]),tuple(xy[j])],fill=c,width=2 if pale else 4)
                if not pale:
                    x,y=xy[j];d.ellipse((x-3,y-3,x+3,y+3),fill=c)
        if overlay is not None:draw(True,overlay)
        draw(False,points);return im
    for t in range(len(fitted)):
        row=Image.new('RGB',(S*5,H),'white');d=ImageDraw.Draw(row)
        row.paste(Image.open(BASE/'crops'/f'{t:04d}.png').resize((S,S)),(0,65))
        d.text((10,8),f'AI fall | {t/fps:.2f}s',font=font,fill='black')
        d.text((10,31),'Unchanged source and timing',font=small,fill=(70,80,90))
        for k,(c,title) in enumerate(zip(clouds,titles)):
            row.paste(panel(c[t],title,target[t] if k in [1,2] else None),((k+1)*S,0))
        row.save(folder/f'{t:04d}.png')
    subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'comparison.mp4')],check=True)
    subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'comparison.mp4'),'-vf','setpts=2*PTS','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'comparison_slow.mp4')],check=True)
    sheet=Image.new('RGB',(S*5,H*6))
    for k,t in enumerate([0,16,24,28,40,63]):sheet.paste(Image.open(folder/f'{t:04d}.png'),(0,k*H))
    sheet.save(OUT/'comparison_sheet.jpg')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    OUT=parser.parse_args().out.resolve();main()
