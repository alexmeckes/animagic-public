"""Known-motion review for the official sample, with both precision paths retained."""
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/salvage_mocapanything/official'


def main():
    old=np.load(OUT/'prediction.npz');new=np.load(OUT/'fp32/prediction.npz')
    parents=new['parents'];S=256;H=330;T=len(new['gt'])
    clouds=[new['gt'],old['position'],new['position'],new['fk']]
    bound=max(float(abs(x).max()) for x in clouds)*1.08
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',15)
    folder=OUT/'review_frames';folder.mkdir(exist_ok=True)
    titles=['Known 3D motion','Old half precision','Fixed joint positions','Fixed rotations / FK']
    def draw_pose(p,title,color):
        im=Image.new('RGB',(S,H),(241,245,249));d=ImageDraw.Draw(im)
        d.text((8,8),title,font=font,fill='black')
        xy=p[:,:2]*[1,-1]*(S*.45/bound)+[S/2,H/2+20]
        for j in np.argsort(p[:,2]):
            pa=parents[j]
            if pa>=0:d.line([tuple(xy[pa]),tuple(xy[j])],fill=color,width=3)
            x,y=xy[j];d.ellipse((x-2,y-2,x+2,y+2),fill=color)
        return im
    for t in range(T):
        row=Image.new('RGB',(S*5,H),'white');d=ImageDraw.Draw(row)
        im=Image.open(OUT/'fp32/crops'/f'{t:04d}.png').resize((S,S));row.paste(im,(0,60))
        d.text((8,8),f'Official input | {t/30:.2f}s',font=font,fill='black')
        for k,(cloud,title) in enumerate(zip(clouds,titles)):
            row.paste(draw_pose(cloud[t],title,(216,120,42) if k==1 else (43,132,166) if k>1 else (85,91,101)),((k+1)*S,0))
        row.save(folder/f'{t:04d}.png')
    subprocess.run(['ffmpeg','-y','-v','error','-framerate','30','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'comparison.mp4')],check=True)
    sheet=Image.new('RGB',(1280,H*6))
    for k,t in enumerate([0,20,40,60,80,108]):sheet.paste(Image.open(folder/f'{t:04d}.png'),(0,k*H))
    sheet.save(OUT/'comparison_sheet.jpg')


if __name__=='__main__':main()
