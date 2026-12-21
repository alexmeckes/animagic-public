"""Known mesh correspondence and diagnostic fall views for the geometric decoder."""
from pathlib import Path
import sys,subprocess
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_geometric_decoder import OUT,PREVIOUS,BASE,RIG
from experiments.review_salvage_hinges import panel,S,H,FONT,SMALL
from animagic.rig import load_rig


def white(path):
    im=Image.open(path).convert('RGBA');bg=Image.new('RGBA',im.size,'white');bg.alpha_composite(im)
    return bg.convert('RGB')


def known():
    z=np.load(OUT/'known_controls.npz');sheet=Image.new('RGB',(S*4,H*len(z['labels'])),'white')
    for i,label in enumerate(z['labels']):
        for k,(view,variant) in enumerate([('side','truth'),('side','decoded'),('three_quarter','truth'),('three_quarter','decoded')]):
            im=Image.new('RGB',(S,H),'white');d=ImageDraw.Draw(im)
            d.text((8,8),str(label),font=FONT,fill='black');d.text((8,30),f'{view} / {variant}',font=SMALL,fill='black')
            im.paste(white(OUT/'known_renders'/view/variant/f'{i:02d}.png').resize((S,S)),(0,60));sheet.paste(im,(k*S,i*H))
    sheet.save(OUT/'known_mesh_sheet.jpg')


def encode(folder,dest):
    subprocess.run(['ffmpeg','-y','-v','error','-framerate','12.8','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(dest)],check=True)
    subprocess.run(['ffmpeg','-y','-v','error','-i',str(dest),'-vf','setpts=2*PTS','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(dest.with_stem(dest.stem+'_slow'))],check=True)
    for label,ids in [('phases',[0,16,24,28,40,63]),('transitions',[8,20,26,30,34,50])]:
        sheet=Image.new('RGB',(S*5,H*len(ids)))
        for row,i in enumerate(ids):sheet.paste(Image.open(folder/f'{i:04d}.png'),(0,row*H))
        sheet.save(dest.with_stem(dest.stem+'_'+label).with_suffix('.jpg'))


def fall(mesh=False):
    rig=load_rig(RIG);z=np.load(OUT/'fall.npz');A=np.load(BASE/'rig_input.npz')['A']
    Q=np.array([[0.,0,1],[0,1,0],[-1,0,0]])
    p=(z['position']-rig.heads[0])@A.T
    clouds=[(z['learned_position']-rig.heads[0])@A.T,(z['prototype_position']-rig.heads[0])@A.T,p,p@Q.T]
    bound=max(.46,max(float(abs(c[:,:,:2]).max()) for c in clouds))*1.12
    titles=['Learned rotations','Previous geometric prototype','Anatomical decoder','Decoder / other view']
    variants=['learned','prototype','decoded','decoded_orthogonal']
    crop=None
    if mesh:
        # One fixed union crop for all variants/frames; no per-frame recentering.
        boxes=[]
        for variant in variants:
            for file in sorted((OUT/'fall_mesh_renders'/variant).glob('*.png')):
                box=Image.open(file).convert('RGBA').getchannel('A').getbbox()
                if box is not None:boxes.append(box)
        crop=(max(0,min(b[0] for b in boxes)-18),max(0,min(b[1] for b in boxes)-18),
              min(576,max(b[2] for b in boxes)+18),min(576,max(b[3] for b in boxes)+18))
    folder=OUT/('mesh_frames' if mesh else 'skeleton_frames');folder.mkdir(exist_ok=True)
    for i in range(64):
        row=Image.new('RGB',(S*5,H),'white');d=ImageDraw.Draw(row)
        row.paste(Image.open(BASE/'crops'/f'{i:04d}.png').resize((S,S)),(0,60))
        d.text((8,8),f'Same AI fall | {i/12.8:.2f}s',font=FONT,fill='black')
        d.text((8,30),'Fixed root | diagnostic comparison',font=SMALL,fill='black')
        for k,title in enumerate(titles):
            if mesh:
                im=Image.new('RGB',(S,H),'white');dd=ImageDraw.Draw(im);dd.text((8,8),title,font=FONT,fill='black')
                dd.text((8,30),'Same mesh and binding',font=SMALL,fill='black')
                subject=white(OUT/'fall_mesh_renders'/variants[k]/f'{i:04d}.png').crop(crop)
                subject.thumbnail((S,S))
                im.paste(subject,((S-subject.width)//2,60+(S-subject.height)//2))
            else:im=panel(clouds[k][i],title,rig,bound)
            row.paste(im,((k+1)*S,0))
        row.save(folder/f'{i:04d}.png')
    encode(folder,OUT/('mesh_comparison.mp4' if mesh else 'skeleton_comparison.mp4'))
    if mesh:
        folder2=OUT/'mesh_preview_frames';folder2.mkdir(exist_ok=True)
        for i in range(64):
            row=Image.open(folder/f'{i:04d}.png');compact=Image.new('RGB',(S*3,H),'white')
            for k,column in enumerate([0,3,4]):compact.paste(row.crop((column*S,0,(column+1)*S,H)),(k*S,0))
            compact.save(folder2/f'{i:04d}.png')
        subprocess.run(['ffmpeg','-y','-v','error','-framerate','12.8','-i',str(folder2/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'mesh_preview.mp4')],check=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['known','skeleton','mesh']);stage=p.parse_args().stage
    known() if stage=='known' else fall(stage=='mesh')
