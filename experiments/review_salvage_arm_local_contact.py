"""Package frozen control renders, with honest labels and checked video decode."""
from pathlib import Path
import json
import subprocess
import sys

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.salvage_arm_local_contact import OUT,BASE
import shutil


def main():
    reports={}
    for variant,origin in [('truth','truth'),('old_correct','truth_start_full'),('old_perturbed','perturbed_full')]:
        for view in ['side','orthogonal']:
            folder=OUT/'mesh_frames'/f'{variant}_{view}';folder.mkdir(parents=True,exist_ok=True)
            for t in range(64):
                source=BASE/'mesh_frames'/f'{origin}_{view}'/f'{t:04d}.png';destination=folder/source.name
                shutil.copy2(source,destination);assert source.read_bytes()==destination.read_bytes()
    candidate='perturbed_start' if (OUT/'perturbed_start.npz').exists() else 'perturbed_rejected'
    label='Local contact repair' if candidate=='perturbed_start' else 'Rejected local contact repair'

    for name,view,variants in [
        ('recovery','orthogonal',[('truth','Known 3D control'),('old_perturbed','Previous fitter'),(candidate,label)]),
        ('source-view','side',[('truth','Exact source view'),('old_perturbed','Previous fitter'),(candidate,label)]),
        ('preservation','orthogonal',[('truth','Known clear motion'),('old_correct','Previous: correct start'),('correct_start','Repair: correct start')]),
    ]:
        folder=OUT/name;folder.mkdir(exist_ok=True)
        frames=[]
        for t in range(64):
            canvas=Image.new('RGB',(1920,400),'white');d=ImageDraw.Draw(canvas)
            for col,(variant,label) in enumerate(variants):
                im=Image.open(OUT/f'mesh_frames/{variant}_{view}/{t:04d}.png')
                if view=='orthogonal':
                    im=im.crop((180,25,460,305)).resize((360,360))
                    canvas.paste(im,(640*col+140,40))
                else:
                    canvas.paste(im,(640*col,40))
                d.text((640*col+12,10),f'{label} | {t/12.8:.2f}s | diagnostic, static body',fill='black',font=ImageFont.load_default(size=16))
            canvas.save(folder/f'{t:04d}.png')
            frames.append(canvas)
        sheet=Image.new('RGB',(1440,1200),'white')
        for i,t in enumerate([0,16,32,48]):
            sheet.paste(frames[t].resize((1440,300)),(0,i*300))
        sheet.save(OUT/(name+'-phases.jpg'))
        for suffix,fps in [('',12.8),('-slow',6.4)]:
            path=OUT/(name+suffix+'.mp4')
            subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(path)],check=True)
            cap=cv2.VideoCapture(str(path));count=0;rate=cap.get(cv2.CAP_PROP_FPS)
            while True:
                ok,im=cap.read()
                if not ok:break
                assert im.shape[:2]==(400,1920)
                count+=1
            cap.release();assert count==64 and abs(rate-fps)<1e-6
            reports[path.name]=dict(decoded_frames=count,fps=rate,size=[1920,400])
    (OUT/'media-validation.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':main()
