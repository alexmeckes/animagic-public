"""Post-hoc colored-hand region check; separate from anatomical landmark accuracy."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from h3_landing_margin import OUT, ROOT
from review_h3_landing_margin import read_video

fps, frames = read_video(OUT/'generated.mp4')
z = np.load(OUT/'arm-tracks.npz')
names = list(z['names'])
rows, sheets = [], []
for t, rgb in enumerate(frames):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:,:,0]>=106)&(hsv[:,:,0]<=132)&(hsv[:,:,1]>=75)&(hsv[:,:,2]>=60)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    eligible = [i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=100]
    chosen = sorted(eligible,key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True)[:2]
    memberships = {}
    for name in ['L_palm','R_palm']:
        x,y = np.rint(z['tracks'][t,names.index(name)]).astype(int)
        memberships[name] = int(labels[y,x])
    okay = len(chosen)==2 and all(v in chosen for v in memberships.values()) and len(set(memberships.values()))==2
    rows.append(dict(frame=t,eligible_components=len(eligible),selected_components=chosen,
                     palm_components=memberships,separate_hand_regions=okay))
    if t in [0,40,80,123]:
        shown=rgb.copy()
        for i in chosen:
            contours,_=cv2.findContours((labels==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(shown,contours,-1,(0,255,0),2)
        im=Image.fromarray(shown).crop((350,300,1050,750));d=ImageDraw.Draw(im)
        d.text((8,8),f'frame {t}: two distinct blue hand regions = {okay}',fill='black')
        sheets.append(im)
report=dict(method='Post-hoc HSV blue hand regions (H106..132,S>=75,V>=60), 3x3 close, two largest components >=100px; test palm tracks in different components.',
            passes=sum(r['separate_hand_regions'] for r in rows),frames=len(rows),rows=rows,
            scope='Texture-specific 2D regional correspondence diagnostic. Contours reviewed at four frames. Does not verify material identity, exact joints, true 3D, or hidden shoulder/legs; same-hue hands and generated colors require visual side continuity review.')
(OUT/'hand-regions.json').write_text(json.dumps(report,indent=2)+'\n')
sheet=Image.new('RGB',(1400,900),'white')
for i,im in enumerate(sheets):sheet.paste(im,(i%2*700,i//2*450))
sheet.save(OUT/'hand-regions.jpg')
paths=[Path(__file__),OUT/'hand-regions.json',OUT/'hand-regions.jpg',OUT/'arm-tracks.npz',OUT/'generated.mp4']
(OUT/'hand-region-hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2)+'\n')
print(json.dumps(dict(separate_hand_region_frames=report['passes'],total_frames=len(rows))))
