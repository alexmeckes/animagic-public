"""Review inference-time memory with exact and inferred joints kept separate."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_mocapanything_memory import OUT,PREVIOUS,BASE,RIG
from experiments.review_salvage_hinges import panel,S,H,FONT,SMALL
from animagic.rig import load_rig
Q=np.array([[0.,0,1],[0,1,0],[-1,0,0]])


def controls(kind):
    rig=load_rig(RIG);z=np.load(OUT/('oracle.npz' if kind=='oracle' else 'predicted_controls.npz'))
    labels=np.load(PREVIOUS/'known_poses.npz')['labels']
    bound=max(.46,float(abs(z['truth']).max()),float(abs(z['before']).max()),float(abs(z['after']).max()))*1.1
    for vi,view in enumerate(['side','three_quarter']):
        sheet=Image.new('RGB',(S*5,H*6),'white')
        for pi,label in enumerate(labels):
            k=vi*6+pi;row=Image.new('RGB',(S*5,H),'white');d=ImageDraw.Draw(row)
            row.paste(Image.open(PREVIOUS/'crops'/view/f'{label}.png').resize((S,S)),(0,60))
            d.text((8,8),f'{label} / {view}',font=FONT,fill='black')
            d.text((8,30),'Exact joint input' if kind=='oracle' else 'Frozen video-joint input',font=SMALL,fill=(65,75,85))
            clouds=[z['truth'][k],z['before'][k,8],z['after'][k,8],z['after'][k,8]@Q.T]
            titles=['Known skeleton','Neutral memory / FK','17-pose memory / FK','Memory FK / 90-degree view']
            for i,(cloud,title) in enumerate(zip(clouds,titles)):
                overlay=z['truth'][k] if i<3 else z['truth'][k]@Q.T
                row.paste(panel(cloud,title,rig,bound,overlay if i else None),((i+1)*S,0))
            sheet.paste(row,(0,pi*H))
        sheet.save(OUT/f'{kind}_{view}.jpg')


def fall():
    rig=load_rig(RIG);old=np.load(PREVIOUS/'candidate/converted.npz');new=np.load(OUT/'converted.npz')
    A=np.load(BASE/'rig_input.npz')['A'];before=old['world_fk']@A.T;after=new['world_fk']@A.T
    clouds=[before,after,before@Q.T,after@Q.T]
    bound=max(.46,max(float(abs(c[:,:,:2]).max()) for c in clouds))*1.12
    titles=['Before / raw rotations','Memory / raw rotations','Before / 90-degree view','Memory / 90-degree view']
    folder=OUT/'fall_frames';folder.mkdir(exist_ok=True)
    for t in range(64):
        row=Image.new('RGB',(S*5,H),'white');d=ImageDraw.Draw(row)
        row.paste(Image.open(BASE/'crops'/f'{t:04d}.png').resize((S,S)),(0,60))
        d.text((8,8),f'Same AI fall | {t/12.8:.2f}s',font=FONT,fill='black')
        d.text((8,30),'Raw GPU output | no kinematic repair',font=SMALL,fill=(65,75,85))
        for i,(cloud,title) in enumerate(zip(clouds,titles)):
            row.paste(panel(cloud[t],title,rig,bound),((i+1)*S,0))
        row.save(folder/f'{t:04d}.png')
    dest=OUT/'fall_comparison.mp4'
    subprocess.run(['ffmpeg','-y','-v','error','-framerate','12.8','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(dest)],check=True)
    subprocess.run(['ffmpeg','-y','-v','error','-i',str(dest),'-vf','setpts=2*PTS','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'fall_comparison_slow.mp4')],check=True)
    for name,ids in [('phases',[0,16,24,28,40,63]),('transitions',[8,20,26,30,34,50])]:
        sheet=Image.new('RGB',(S*5,H*len(ids)))
        for i,t in enumerate(ids):sheet.paste(Image.open(folder/f'{t:04d}.png'),(0,i*H))
        sheet.save(OUT/f'fall_{name}.jpg')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['oracle','predicted'])
    kind=p.parse_args().stage;controls(kind)
    if kind=='predicted':fall()
