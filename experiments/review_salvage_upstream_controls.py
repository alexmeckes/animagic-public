"""Raw inference versus known rendered poses; no cleanup in any panel."""
from pathlib import Path
import sys,subprocess,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_mocapanything_upstream_controls import OUT,BASE,RIG,LABELS,VIEWS
from experiments.review_salvage_hinges import panel,S,H,FONT,SMALL
from animagic.rig import load_rig


def controls(candidate=False):
    rig=load_rig(RIG);base=np.load(OUT/'baseline/controls.npz');folder=OUT/('candidate' if candidate else 'baseline')
    new=np.load(folder/'controls.npz');bound=max(.46,float(abs(base['truth']).max()),float(abs(new['fk']).max()))*1.1
    for vi,view in enumerate(VIEWS):
        sheet=Image.new('RGB',(S*5,H*6),'white')
        for pi,label in enumerate(LABELS):
            k=vi*6+pi;row=Image.new('RGB',(S*5,H),'white');d=ImageDraw.Draw(row)
            row.paste(Image.open(OUT/'crops'/view/f'{label}.png').resize((S,S)),(0,60))
            d.text((8,8),f'{label} / {view}',font=FONT,fill='black')
            d.text((8,30),'Known render | 16 identical frames',font=SMALL,fill=(65,75,85))
            if candidate:
                clouds=[base['truth'][k],base['position'][k,8],new['position'][k,8],new['fk'][k,8]]
                titles=['Known skeleton','Baseline raw joints','New reference / raw joints','New reference / raw FK']
            else:
                clouds=[base['truth'][k],base['position'][k,8],base['fk'][k,8],base['oracle_fk'][k,8]]
                titles=['Known skeleton','Raw video-to-joints','Raw learned rotations / FK','Exact joints to rotations / FK']
            for i,(cloud,title) in enumerate(zip(clouds,titles)):
                row.paste(panel(cloud,title,rig,bound,base['truth'][k] if i else None),((i+1)*S,0))
            sheet.paste(row,(0,pi*H))
        sheet.save(folder/f'controls_{view}.jpg')


def fall():
    rig=load_rig(RIG);old=np.load(BASE/'converted.npz');new=np.load(OUT/'candidate/converted.npz')
    A=np.load(BASE/'rig_input.npz')['A'];a=np.deg2rad(90);Q=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    fps=12.8
    for view in ['source','orthogonal']:
        rotate=A.T if view=='source' else A.T@Q.T
        clouds=[old['world_pose']@rotate,new['world_pose']@rotate,old['world_fk']@rotate,new['world_fk']@rotate]
        bound=max(.46,max(float(abs(c[:,:,:2]).max()) for c in clouds))*1.12
        titles=['Before / raw joints','New reference / raw joints','Before / raw rotations','New reference / raw rotations']
        folder=OUT/'candidate'/f'fall_frames_{view}';folder.mkdir(exist_ok=True)
        for t in range(64):
            row=Image.new('RGB',(S*5,H),'white');d=ImageDraw.Draw(row)
            row.paste(Image.open(BASE/'crops'/f'{t:04d}.png').resize((S,S)),(0,60))
            d.text((8,8),f'Same AI fall | {t/fps:.2f}s',font=FONT,fill='black')
            d.text((8,30),f'Raw model outputs | {view} view',font=SMALL,fill=(65,75,85))
            for i,(cloud,title) in enumerate(zip(clouds,titles)):
                row.paste(panel(cloud[t],title,rig,bound),((i+1)*S,0))
            row.save(folder/f'{t:04d}.png')
        dest=OUT/'candidate'/f'fall_{view}.mp4'
        subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(dest)],check=True)
        subprocess.run(['ffmpeg','-y','-v','error','-i',str(dest),'-vf','setpts=2*PTS','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(dest.with_stem(dest.stem+'_slow'))],check=True)
        sheet=Image.new('RGB',(S*5,H*6))
        for i,t in enumerate([0,16,24,28,40,63]):sheet.paste(Image.open(folder/f'{t:04d}.png'),(0,i*H))
        sheet.save(dest.with_suffix('.jpg'))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['baseline','candidate'])
    candidate=p.parse_args().stage=='candidate';controls(candidate)
    if candidate:fall()
