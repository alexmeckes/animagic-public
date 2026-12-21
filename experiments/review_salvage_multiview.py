"""Frame-aligned preview and consistency evidence; no automatic acceptance."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.salvage_fall_multiview import OUT
from experiments.salvage_goofy_fall_rdmesh import sha,dump


def main():
    p=json.loads((OUT/'protocol.json').read_text());folder=OUT/'review';folder.mkdir(exist_ok=True)
    names=['000000_process_input.mp4']+[f'000000_v{i:03d}.mp4' for i in range(1,5)]
    labels=['Source input','Generated +60°','Generated +120°','Generated +180°','Generated +240°']
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
    videos=[];metadata={}
    for name in names:
        path=OUT/'outputs'/name;cap=cv2.VideoCapture(str(path));frames=[];fps=cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok,f=cap.read()
            if not ok:break
            frames.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
        cap.release();assert len(frames)==41,(name,len(frames))
        videos.append(frames);metadata[name]={'frames':len(frames),'file_fps':fps,'sha256':sha(path)}
    overlay=Image.new('RGBA',(1152,832),(0,0,0,0));d=ImageDraw.Draw(overlay)
    for i,label in enumerate(labels):
        x,y=i%3*384,i//3*416;d.rectangle((x,y,x+383,y+31),fill='#19202a');d.text((x+8,y+5),label,font=font,fill='white')
    d.rectangle((768,416,1152,832),fill='#19202a')
    d.multiline_text((790,480),'Same saved fall\n41 source samples\nFour generated views\n\nRetimed to 5 seconds\nNo loop\n\nAngles and hidden motion\nare inferred, unverified.',font=font,fill='white',spacing=10)
    overlay.save(folder/'labels.png')
    # Use saved original frame indices, not the model's hardcoded 10 fps.
    # Nearest sample holds preserve the original 120-frame / 24-fps timeline.
    frame_map=np.abs(np.arange(120)[:,None]-np.asarray(p['source_indices'])[None]).argmin(1)
    retimed=[]
    for name,frames in zip(names,videos):
        target=folder/('retimed_'+name);retimed.append(target)
        encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','576x576',
            '-r','24','-i','-','-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p',str(target)],stdin=subprocess.PIPE)
        for i in frame_map:encoder.stdin.write(frames[i].tobytes())
        encoder.stdin.close();assert encoder.wait()==0
    dump(folder/'preview_frame_map.json',{'source_indices':p['source_indices'],'preview_to_generated_frame':frame_map.tolist(),
        'fps':24,'frames':120,'method':'Nearest source-time sample holds; no motion interpolation or new generated frames.'})
    cmd=['ffmpeg','-v','error','-y']
    for name in retimed:cmd+=['-i',str(name)]
    cmd+=['-i',str(folder/'labels.png')]
    filters=';'.join(f'[{i}:v]scale=384:384,pad=384:416:0:32[v{i}]' for i in range(5))
    filters+=';[v0][v1][v2][v3][v4]xstack=inputs=5:layout=0_0|384_0|768_0|0_416|384_416:fill=black[g];[g][5:v]overlay=0:0[o]'
    cmd+=['-filter_complex',filters,'-map','[o]','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(folder/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(folder/'comparison.mp4'),'-vf','setpts=2*PTS','-an','-c:v','libx264','-crf','18',str(folder/'comparison_slow.mp4')],check=True)
    for phase,samples in [('action',[0,8,13,17,20]),('landing',[21,24,28,33,40])]:
        sheet=Image.new('RGB',(1280,1400),'#19202a');d=ImageDraw.Draw(sheet)
        for row,idx in enumerate(samples):
            for col,frames in enumerate(videos):
                sheet.paste(Image.fromarray(frames[idx]).resize((256,256)),(col*256,row*280+24))
                d.text((col*256+4,row*280+2),f'{labels[col]} / {p["source_times"][idx]:.2f}s',font=font,fill='white')
        sheet.save(folder/(phase+'_sheet.jpg'))
    dump(folder/'artifacts.json',{'status':'needs_review','files':metadata,'source_times':p['source_times'],
        'inferred':'Novel views, camera angles and hidden limb motion; no 3D ground truth.',
        'scope':'Retimed frame correspondence does not establish actual synchronization. Check action phases and initial/final identity before correspondence/solve.',
        'hashes':{str(f):sha(f) for f in folder.iterdir() if f.suffix in ['.mp4','.jpg']}})
    print('Comparison and both action sheets ready',flush=True)


if __name__=='__main__':main()
