"""Separate source/old/new comparisons for spatial shapes and tracked surfaces."""
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont

R=Path(__file__).resolve().parents[1]
P=R/'experiments/out/dog_turn_hop_spatial_guidance'
B=R/'experiments/out/dog_turn_hop_stage1_overlap'


def font(n,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)


def place(im,p,box):
    p=p.convert('RGBA')
    p.thumbnail(box[2:],Image.Resampling.LANCZOS)
    im.paste(p,(box[0]+(box[2]-p.width)//2,box[1]+(box[3]-p.height)//2),p)


def paths(method,view,i):
    old=method
    return [P/f'input/{i:04d}.png',B/f'render-{old}-{view}/{i:04d}.png',P/f'render-{method}-{view}/{i:04d}.png']


def main():
    for method in (['independent','tracked'] if (P/'candidate/deformations_vertices.npy').exists() else ['independent']):
        for view in ['x','minus_x','quarter']:
            folder=P/f'comparison-{method}-{view}-frames'
            folder.mkdir(exist_ok=True)
            for i in range(31):
                im=Image.new('RGB',(1500,750),'#e7edf4')
                d=ImageDraw.Draw(im)
                d.rectangle((0,0,1500,95),fill='#14283b')
                title='POSE RECONSTRUCTION' if method=='independent' else 'MESH TRACKING'
                d.text((24,14),title+'  |  Direct shape guidance inside ActionMesh',font=font(34,True),fill='white')
                d.text((24,61),'Same video and opening mesh. Guide the spatial decoder at frames 16-19.',font=font(23),fill='#c0d3e6')
                labels=[('AI VIDEO','Generated source, same timestamp'),('BASELINE','Previous overlap recovery'),('NEW TEST','Spatially guided latents')]
                for k,((label,sub),path) in enumerate(zip(labels,paths(method,view,i))):
                    x=k*500+10
                    d.rounded_rectangle((x,110,x+480,624),radius=12,fill='#f8fafc')
                    d.text((x+12,126),label,font=font(27,True),fill='#142d46')
                    d.text((x+12,166),sub,font=font(21),fill='#476078')
                    place(im,Image.open(path),(x+5,200,470,385))
                    sub2='Image evidence' if k==0 else ('Independent shape; no tracking' if method=='independent' else 'Same mesh vertices across time')
                    d.text((x+12,594),sub2,font=font(21),fill='#476078')
                d.text((24,645),f'{i/6:.2f} s | frame {i:02d}/30 | '+('Unchanged frozen interval' if i<16 else ('SHAPE TARGET: not independent recovery' if i in [16,17,18,19] else 'Unchanged latent: inspect tracking effects')),font=font(24,True),fill='#142d46')
                d.text((24,683),'Raw decoded diagnostic meshes; no skeleton, game export, smoothing or manual vertex edits.',font=font(22),fill='#6b4e2d')
                d.text((24,716),'Shape guidance at 16-19. Other latent frames frozen. Inferred targets; no manual vertex repair.',font=font(18),fill='#476078')
                im.save(folder/f'{i:04d}.png')
            for start in [0,8,16,24]:
                count=min(8,31-start)
                sheet=Image.new('RGB',(1500,260*count),'#e7edf4')
                d=ImageDraw.Draw(sheet)
                for row,i in enumerate(range(start,start+count)):
                    d.text((10,row*260+4),f'f{i:02d} / {i/6:.2f}s | AI video / overlap baseline / spatial guidance | {method}, {view}',font=font(20),fill='#142d46')
                    for k,path in enumerate(paths(method,view,i)):
                        place(sheet,Image.open(path),(k*500+5,row*260+30,490,225))
                sheet.save(P/f'review-{method}-{view}-{start:02d}.jpg',quality=95)
                sheet.thumbnail((1050,1500))
                sheet.save(P/f'compact-{method}-{view}-{start:02d}.jpg',quality=95)
            video=P/f'comparison-{method}-{view}.mp4'
            subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-frames:v','31','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(video)],check=True)
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(video),'-filter_complex','fps=6,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(video.with_suffix('.gif'))],check=True)
            subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
    print('All requested comparison videos fully decoded; native 6fps, no interpolation.')


if __name__=='__main__':
    main()
