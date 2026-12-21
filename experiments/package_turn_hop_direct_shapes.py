"""Readable pose comparisons; five static samples must not be sold as animation."""
from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont

R=Path(__file__).resolve().parents[1]
P=R/'experiments/out/dog_turn_hop_direct_shapes'
B=R/'experiments/out/dog_turn_hop_latent_shapes'
O=R/'experiments/out/dog_turn_hop_stage1_overlap'
pr=json.loads((P/'protocol.json').read_text())


def font(n,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)


def place(im,p,box):
    p=p.convert('RGBA')
    p.thumbnail(box[2:],Image.Resampling.LANCZOS)
    im.paste(p,(box[0]+(box[2]-p.width)//2,box[1]+(box[3]-p.height)//2),p)


def paths(view,i,baseline):
    root=B if baseline=='original' else O
    return [P/f'input/{i:04d}.png',root/f'render-independent-{view}/{i:04d}.png',P/f'render-direct-{view}/{i:04d}.png']


for baseline in ['original','overlap']:
    for view in ['x','minus_x','quarter']:
        for i in pr['frames']:
            im=Image.new('RGB',(1500,760),'#e7edf4')
            d=ImageDraw.Draw(im)
            d.rectangle((0,0,1500,95),fill='#14283b')
            d.text((24,14),'Can the same frame produce a better 3D pose?',font=font(34,True),fill='white')
            d.text((24,60),'Same conditioned image and spatial decoder. Compare motion-based and single-image reconstruction.',font=font(22),fill='#c0d3e6')
            labels=[('AI VIDEO','Same source pose'),('MOTION-BASED SHAPE','Stage I: '+('original windows' if baseline=='original' else 'more-history windows')),('DIRECT FRAME TO 3D','ActionMesh\'s TripoSG / Stage 0')]
            for k,((title,sub),path) in enumerate(zip(labels,paths(view,i,baseline))):
                x=k*500+10
                d.rounded_rectangle((x,110,x+480,635),radius=12,fill='#f8fafc')
                d.text((x+12,128),title,font=font(25,True),fill='#142d46')
                d.text((x+12,166),sub,font=font(22),fill='#476078')
                place(im,Image.open(path),(x+5,202,470,390))
                d.text((x+12,603),'Generated image' if k==0 else 'Raw mesh; no point tracking or rig',font=font(20),fill='#476078')
            d.text((24,655),f'Frame {i} | {i/6:.2f} s in source | '+('Opening replay control' if i==0 else 'Jump / landing challenge pose'),font=font(24,True),fill='#142d46')
            d.text((24,697),'Static pose test, not an animation. Hidden limbs, scale and orientation remain inferred.',font=font(22),fill='#6b4e2d')
            d.text((24,730),'Fixed common render cameras. No shape repair, smoothing, per-pose alignment or part removal.',font=font(19),fill='#476078')
            im.save(P/f'comparison-{baseline}-{view}-{i:04d}.png')
        sheet=Image.new('RGB',(1500,300*len(pr['frames'])),'#e7edf4')
        d=ImageDraw.Draw(sheet)
        for row,i in enumerate(pr['frames']):
            d.text((12,row*300+5),f'f{i:02d} / {i/6:.2f}s | source / {baseline} Stage I shape / direct Stage 0 shape | {view}',font=font(22),fill='#142d46')
            for k,path in enumerate(paths(view,i,baseline)):
                place(sheet,Image.open(path),(k*500+5,row*300+36,490,260))
        sheet.save(P/f'review-{baseline}-{view}.jpg',quality=95)
        sheet.thumbnail((1200,1500))
        sheet.save(P/f'compact-{baseline}-{view}.jpg',quality=95)
print('Packaged five static poses under three cameras, against both frozen motion predictions.')
