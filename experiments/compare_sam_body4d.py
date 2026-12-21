"""Compose source and fixed-view diagnostic renders at native video timing."""
from pathlib import Path
import argparse
import json
import subprocess
import cv2
from PIL import Image, ImageDraw, ImageFont

p=argparse.ArgumentParser();p.add_argument('case',choices=['control','fall','human-fall','human-fall-camera','human-roll','human-roll-root','human-jump-turn','human-jump-turn-trajectory-bounded','human-suite-walk','human-suite-run','human-suite-jump','human-suite-use']);p.add_argument('--reference-camera',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1]/'experiments/out/sam_body4d'/a.case
meta=json.loads((root/'input.json').read_text());raw=root/'output';out=raw/'reference_camera' if a.reference_camera else raw
folder=out/'comparison_frames';folder.mkdir(exist_ok=True)
cap=cv2.VideoCapture(str(root/'input.mp4'))
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',19)
chosen=[round(i*(meta['frames']-1)/7) for i in range(8)]
sheet=Image.new('RGB',(960,8*220),(240,242,245));draw=ImageDraw.Draw(sheet)
for i in range(meta['frames']):
    ok,bgr=cap.read();assert ok
    panels=[Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)),Image.open((raw/'orthogonal' if a.reference_camera else out/'camera_side')/f'{i:04d}.png'),Image.open(out/'orthogonal'/f'{i:04d}.png')]
    frame=Image.new('RGB',(1536,320),(32,39,51));d=ImageDraw.Draw(frame)
    titles=['Source video','Raw camera-coordinate side view','Reference-camera-aligned side view'] if a.reference_camera else ['Source video','Recovered body - camera side','Recovered body - orthogonal']
    for col,(im,title) in enumerate(zip(panels,titles)):
        frame.paste(im.resize((512,288),Image.Resampling.LANCZOS),(col*512,32));d.text((col*512+12,5),title,font=font,fill='white')
    frame.save(folder/f'{i:04d}.png')
    if i in chosen:
        row=chosen.index(i);sheet.paste(frame.resize((960,200),Image.Resampling.LANCZOS),(0,row*220));draw.text((10,row*220+203),f'Frame {i} | {i/meta["fps"]:.2f}s',fill='black')
cap.release()
sheet.save(out/'comparison.jpg',quality=92)
subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(meta['fps']),'-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(out/'comparison.mp4')],check=True)
