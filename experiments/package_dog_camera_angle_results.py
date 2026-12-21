"""Two-view input/recovery presentation and same-camera truth comparisons."""
from pathlib import Path
import subprocess
from PIL import Image,ImageDraw,ImageFont

P=Path(__file__).resolve().parent/'out/dog_camera_angle'
PREFIX='render-opening-axis'


def font(n,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)


def place(image,path,box):
    p=Image.open(path).convert('RGBA');p.thumbnail(box[2:],Image.Resampling.LANCZOS)
    image.paste(p,(box[0]+(box[2]-p.width)//2,box[1]+(box[3]-p.height)//2),p)


def video(folder,out):
    subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-frames:v','31','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(out)],check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(out),'-filter_complex','fps=6,scale=1120:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(out.with_suffix('.gif'))],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(out),'-f','null','-'],check=True)


def main():
    for view in ['side','opposite','quarter']:
        folder=P/f'comparison-{view}-frames';folder.mkdir(exist_ok=True)
        for i in range(31):
            im=Image.new('RGB',(1500,740),'#e7edf4');d=ImageDraw.Draw(im)
            d.rectangle((0,0,1500,95),fill='#14283b')
            d.text((24,15),'Same 3D motion, two source camera angles',font=font(34,True),fill='white')
            d.text((24,62),'All three meshes below use the SAME review camera. Camera differences are in the input videos.',font=font(22),fill='#c0d3e6')
            for k,(name,label,sub) in enumerate([('truth','KNOWN 3D MOTION','Exact rendered reference'),('side','SIDE-INPUT RECOVERY','ActionMesh: raw generated mesh'),('quarter','3/4-INPUT RECOVERY','ActionMesh: raw generated mesh')]):
                x=k*500+10;d.rounded_rectangle((x,110,x+480,625),radius=12,fill='#f8fafc')
                d.text((x+12,128),label,font=font(26,True),fill='#142d46');d.text((x+12,168),sub,font=font(22),fill='#476078')
                place(im,P/f'{PREFIX}-{name}-{view}/{i:04d}.png',(x+5,205,470,390))
            d.text((24,644),f'Frame{i:02d}/30 | {i/6:.2f}s | Static input cameras; identical motion and settings',font=font(24,True),fill='#142d46')
            d.text((24,683),'Known-render control. Fixed opening alignment; quarter alignment corrected after review. No new rig.',font=font(21),fill='#6b4e2d')
            im.save(folder/f'{i:04d}.png')
        for start in [0,8,16,24]:
            count=min(8,31-start);sheet=Image.new('RGB',(1500,260*count),'#e7edf4');d=ImageDraw.Draw(sheet)
            for row,i in enumerate(range(start,start+count)):
                d.text((12,row*260+4),f'f{i:02d} / {i/6:.2f}s | truth / side input recovery / quarter input recovery | shared {view} view',font=font(20),fill='#142d46')
                for k,n in enumerate(['truth','side','quarter']):
                    place(sheet,P/f'{PREFIX}-{n}-{view}/{i:04d}.png',(k*500+5,row*260+30,490,225))
            sheet.save(P/f'review-{view}-{start:02}.jpg',quality=95);sheet.thumbnail((1050,1500));sheet.save(P/f'compact-{view}-{start:02}.jpg',quality=95)
        video(folder,P/f'comparison-{view}.mp4')
    folder=P/'input-and-recovery-frames';folder.mkdir(exist_ok=True)
    for i in range(31):
        im=Image.new('RGB',(1440,1110),'#e7edf4');d=ImageDraw.Draw(im)
        d.rectangle((0,0,1440,100),fill='#14283b');d.text((24,17),'Does a different source angle help?',font=font(36,True),fill='white')
        d.text((24,65),'Identical known motion. Top: input videos. Bottom: raw recoveries under one shared camera.',font=font(22),fill='#c0d3e6')
        for k,(name,label) in enumerate([('side','SIDE INPUT'),('quarter','ELEVATED THREE-QUARTER INPUT')]):
            x=k*720+12;d.rounded_rectangle((x,114,x+696,1028),radius=12,fill='#f8fafc')
            d.text((x+15,134),label,font=font(27,True),fill='#142d46')
            place(im,P/name/f'input/{i:04d}.png',(x+8,182,680,350))
            d.text((x+15,543),'Known rendered video',font=font(22),fill='#476078')
            d.line((x+12,584,x+684,584),fill='#c0d3e6',width=2)
            place(im,P/f'{PREFIX}-{name}-quarter/{i:04d}.png',(x+8,604,680,365))
            d.text((x+15,986),'Recovered mesh: same review camera',font=font(22),fill='#476078')
        d.text((24,1046),f'{i/6:.2f}s | Frame{i:02d}/30 | Native6fps. Fixed opening alignment; no new rig or mesh repair.',font=font(22),fill='#6b4e2d')
        d.text((24,1080),'Three-quarter opening alignment was corrected after review; absolute pose scores are exploratory.',font=font(19),fill='#476078')
        im.save(folder/f'{i:04d}.png')
    video(folder,P/'input-and-recovery.mp4')
    print('Four native6fps comparisons and GIFs packaged; all MP4s fully decoded.')


if __name__=='__main__':
    main()
