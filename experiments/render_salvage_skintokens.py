"""Fast synchronized geometry comparison; shaded LBS, not engine playback."""
from pathlib import Path
import json
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from animagic.rig import load_rig
from animagic.stages.motion_quality import sha256

OUT=Path('experiments/out/salvage_skintokens')
NAMES=['raw_dense','raw_four','post_dense','post_four']


def main():
    rig=load_rig(OUT/'evaluation_reference.npz');faces=rig.faces
    paths=[OUT/n/'evaluated.npz' for n in NAMES]
    clips=[np.load(p)['verts'] for p in paths]
    low=np.min([v.min((0,1)) for v in clips],0);high=np.max([v.max((0,1)) for v in clips],0)
    center=(low+high)/2;scale=330/max(np.linalg.norm(high-low),.01)
    # Opposite three-quarter views, identical projection and timing for all rows.
    directions=np.array([[1,-.6,.25],[-1,-.6,.25]],float);directions/=np.linalg.norm(directions,axis=1)[:,None]
    bases=[]
    for d in directions:
        right=np.cross([0,0,1],d);right/=np.linalg.norm(right);up=np.cross(d,right);bases.append((d,right,up))
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    labels=Image.new('RGB',(1200,800),'#e6ebef');draw=ImageDraw.Draw(labels)
    for i,name in enumerate(NAMES):
        x=(i%2)*600;y=(i//2)*400;draw.rectangle((x,y,x+599,y+35),fill='#19202a');draw.text((x+12,y+7),name.replace('_',' '),font=font,fill='white')
    writer=cv2.VideoWriter(str(OUT/'comparison_tmp.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),60,(1200,800))
    if not writer.isOpened():raise RuntimeError('Video encoder unavailable')
    selected=[]
    for t in range(84): # Drop the duplicate closure key only in the review video.
        canvas=np.array(labels)[:,:,::-1].copy()
        for i,clip in enumerate(clips):
            v=clip[t];tri=v[faces];normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-12)
            shade=np.clip(60+160*np.abs(normals@np.array([.3,-.4,.866])),0,255).astype(np.uint8)
            for side,(direction,right,up) in enumerate(bases):
                xy=np.c_[(v-center)@right,-(v-center)@up]*scale+[(i%2)*600+side*300+150,(i//2)*400+220]
                polygons=np.rint(xy[faces]).astype(np.int32)
                for f in np.argsort(tri.mean(1)@direction):
                    c=int(shade[f]);cv2.fillConvexPoly(canvas,polygons[f],(min(c+12,255),c,c))
        writer.write(canvas)
        if t in [0,7,14,21,28,35]:selected.append(Image.fromarray(canvas[:,:,::-1]))
    writer.release()
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/'comparison_tmp.mp4'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'comparison.mp4')],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(OUT/'comparison.mp4'),'-f','null','-'],check=True,capture_output=True)
    sheet=Image.new('RGB',(1200,1200))
    for i,img in enumerate(selected):sheet.paste(img.resize((600,400)),(i%2*600,i//2*400))
    sheet.save(OUT/'comparison_sheet.png')
    (OUT/'comparison_manifest.json').write_text(json.dumps({'inputs':{str(p):sha256(p) for p in paths},'video_sha256':sha256(OUT/'comparison.mp4'),
        'fps':60,'unique_frames':84,'scope':'Untextured LBS comparison, both sides, fixed scale and phase. Dense weights are not represented by four-influence GLBs. No engine check.'},indent=2)+'\n')

if __name__=='__main__':main()
