"""Compare the frozen direction baseline and anatomical candidate in two views."""
from pathlib import Path
import sys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_mocapanything_hinges import OUT, BASE, BEFORE, RIG
from animagic.rig import load_rig

FONT=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',15)
SMALL=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',12)
S=300;H=360


def panel(points,title,rig,bound,overlay=None):
    im=Image.new('RGB',(S,H),(241,245,249));d=ImageDraw.Draw(im)
    d.text((8,8),title,font=FONT,fill=(20,30,40))
    d.text((8,30),'Root fixed | orange R, blue L',font=SMALL,fill=(65,75,85))
    def draw(pts,pale):
        xy=pts[:,:2]*[1,-1]*(S*.43/bound)+[S/2,210]
        for j in np.argsort(pts[:,2]):
            p=rig.parents[j];name=rig.bone_names[j]
            color=(211,218,225) if pale else (219,118,28) if name.startswith('R_') else (41,130,190) if name.startswith('L_') else (73,83,96)
            if p>=0:d.line([tuple(xy[p]),tuple(xy[j])],fill=color,width=2 if pale else 4)
            if not pale:
                x,y=xy[j];d.ellipse((x-3,y-3,x+3,y+3),fill=color)
    if overlay is not None:draw(overlay,True)
    draw(points,False);return im


def main(controls=False):
    rig=load_rig(RIG);A=np.load(BASE/'rig_input.npz')['A']
    a=np.deg2rad(90);Q=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    if controls:
        z=np.load(OUT/'controls.npz');cloud=(z['position']-rig.heads[0])@A.T
        bound=max(.5,float(abs(cloud).max()))*1.08
        for label,ids in [('right_angle',[i for i,n in enumerate(z['labels']) if ' 90 deg' in n]),
                          ('limits',[i for i,n in enumerate(z['labels']) if ' 145 deg' in n or ' 150 deg' in n]),
                          ('rest',[0,1])]:
            sheet=Image.new('RGB',(S*2,H*len(ids)))
            for row,i in enumerate(ids):
                sheet.paste(panel(cloud[i],str(z['labels'][i]),rig,bound),(0,row*H))
                sheet.paste(panel(cloud[i]@Q.T,'90-degree second view',rig,bound),(S,row*H))
            sheet.save(OUT/f'controls_{label}.jpg')
        return
    old=np.load(BEFORE);new=np.load(OUT/'motion.npz');fps=float(new['fps'])
    before=(old['position']-rig.heads[0])@A.T;after=(new['position']-rig.heads[0])@A.T
    target=(new['target']-rig.heads[0])@A.T
    clouds=[before,after,before@Q.T,after@Q.T]
    bound=max(.42,max(float(abs(c[:,:,:2]).max()) for c in clouds))*1.13
    titles=['Before / source view','Hinges / source view','Before / 90-degree view','Hinges / 90-degree view']
    folder=OUT/'review_frames';folder.mkdir(exist_ok=True)
    for t in range(len(after)):
        row=Image.new('RGB',(S*5,H),'white');d=ImageDraw.Draw(row)
        row.paste(Image.open(BASE/'crops'/f'{t:04d}.png').resize((S,S)),(0,60))
        d.text((8,8),f'Same AI fall | {t/fps:.2f}s',font=FONT,fill='black')
        d.text((8,30),'Gray = inferred targets, not pixel tracks',font=SMALL,fill=(65,75,85))
        for k,(cloud,title) in enumerate(zip(clouds,titles)):
            overlay=target[t] if k<2 else target[t]@Q.T
            row.paste(panel(cloud[t],title,rig,bound,overlay),((k+1)*S,0))
        row.save(folder/f'{t:04d}.png')
    subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'comparison.mp4')],check=True)
    subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'comparison.mp4'),'-vf','setpts=2*PTS','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'comparison_slow.mp4')],check=True)
    for label,ids in [('phases',[0,16,24,28,40,63]),('transitions',[10,20,26,30,34,50])]:
        sheet=Image.new('RGB',(S*5,H*len(ids)))
        for k,t in enumerate(ids):sheet.paste(Image.open(folder/f'{t:04d}.png'),(0,k*H))
        sheet.save(OUT/f'comparison_{label}.jpg')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--controls',action='store_true')
    main(parser.parse_args().controls)
