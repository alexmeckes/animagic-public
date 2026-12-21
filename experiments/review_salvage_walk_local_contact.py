"""Normal/slow source, before and after arm recovery review."""
import json,sys,subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_local_contact import OUT,BASE
import shutil
WALK=ROOT/'experiments/out/salvage_walk_first'


def main():
    candidate='candidate'if(OUT/'candidate.npz').exists()else'rejected'
    trial_label='Local contact repair'if candidate=='candidate'else'Rejected local contact trial'
    for view in ['side','orthogonal']:
        folder=OUT/'mesh_frames'/f'baseline_{view}';folder.mkdir(parents=True,exist_ok=True)
        for t in range(64):
            source=BASE/'mesh_frames'/f'candidate_{view}'/f'{t:04d}.png';dst=folder/source.name;shutil.copy2(source,dst);assert source.read_bytes()==dst.read_bytes()
    stages=json.loads((WALK/'stages.json').read_text());info=json.loads(Path(stages['inputs']['conditioning']).read_text());fps=info['fps']
    cap=cv2.VideoCapture(str(WALK/'reference.mp4'));source=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        source.append(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
    cap.release()
    for name in ['comparison','other-view']:
        folder=OUT/name;folder.mkdir(exist_ok=True);phases=[]
        for t,index in enumerate(info['selected_indices']):
            if name=='comparison':
                panels=[('AI source',source[index]),('Before this repair',Image.open(OUT/f'mesh_frames/baseline_side/{t:04d}.png')),(trial_label,Image.open(OUT/f'mesh_frames/{candidate}_side/{t:04d}.png'))];w=426;h=280
            else:
                panels=[(label,Image.open(OUT/f'mesh_frames/{v}_orthogonal/{t:04d}.png')) for v,label in [('baseline','Previous: alternate view'),(candidate,trial_label+': alternate view')]];w=640;h=400
            canvas=Image.new('RGB',(1280,h),'white');d=ImageDraw.Draw(canvas)
            for col,(label,im) in enumerate(panels):
                canvas.paste(im.resize((w,240 if w==426 else 360)),(col*w,30));d.text((col*w+8,8),f'{label} | {t/fps:.2f}s',fill='black')
            canvas.save(folder/f'{t:04d}.png')
            if t in [0,18,36,54]:phases.append(canvas)
        sheet=Image.new('RGB',(1280,h*4),'white')
        for i,im in enumerate(phases):sheet.paste(im,(0,i*h))
        sheet.save(OUT/(name+'-phases.jpg'))
        for suffix,rate in [('',fps),('-slow',fps/2)]:
            subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(rate),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/(name+suffix+'.mp4'))],check=True)


if __name__=='__main__':main()
