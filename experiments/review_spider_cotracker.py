"""Package the frozen tracking trial; no changed tracking gates or extra inference."""
from pathlib import Path
import json,hashlib
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/spider_walk_v2';D=P/'video-guided/cotracker'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
report=json.loads((D/'tracking-evaluation.json').read_text());labels=json.loads((D/'evaluation-labels.json').read_text());audit=json.loads((D/'rejection-audit.json').read_text());counts=Counter(row['rejection'] or 'accepted' for row in audit['rows']);audit['rejection_counts']=dict(counts);audit['upstream_visibility']='Cached CoTrackerPredictor thresholds the model visibility at0.9 and returns booleans; local >0.5 tests these flags, not raw probabilities.';dump(D/'rejection-audit.json',audit)
# Repair display-only header formatting without changing tracker or original protocol.
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
for f in labels['frames']:
 path=D/f'audit-{f:02d}.jpg';im=Image.open(path).convert('RGB');dr=ImageDraw.Draw(im);dr.rectangle((0,0,1440,39),fill='#17202b')
 for col,name in enumerate(['BASELINE / LK','CANDIDATE / CoTracker3']):dr.text((col*720+12,10),f'{name} / {f/6:.2f}s / green: audit, cyan: accepted track',fill='white',font=font)
 im.save(path)
# One readable failure explanation: marks are manual audit locations, not all tracker predictions.
f=16;idx=labels['frames'].index(f);canvas=Image.new('RGB',(1200,760),'#18212d');dr=ImageDraw.Draw(canvas);title=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',27);small=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',20)
dr.text((24,18),'TRACKING TEST / visible feet can still lose their tracks',font=title,fill='white')
box=(350,230,1130,1050);im=Image.open(P/f'source-frames/{f:04d}.png').convert('RGB').crop(box).resize((624,656));di=ImageDraw.Draw(im)
for leg,xy in enumerate(labels['xy'][idx]):
 if not labels['valid'][idx][leg]:continue
 row=next(r for r in audit['rows'] if r['frame']==f and r['leg']==leg);color='#29c9ee' if row['rejection'] is None else '#ffab35';x=(xy[0]-box[0])*.8;y=(xy[1]-box[1])*.8;di.ellipse((x-9,y-9,x+9,y+9),outline='#202632',width=5);di.ellipse((x-8,y-8,x+8,y+8),outline=color,width=3);di.text((x+11,y-10),str(leg+1),fill='#102030',font=small)
canvas.paste(im,(20,65));dr.text((678,80),'2.67 seconds: 7 visible tips checked',font=small,fill='white');dr.text((678,120),'1 accepted / 6 rejected',font=title,fill='#ffab35')
for i,row in enumerate(r for r in audit['rows'] if r['frame']==f):
 reason=row['rejection'];description='Accepted' if reason is None else 'Queried pixel marked hidden' if reason=='visibility' else f'Anchors disagree by {row["agreement_pixels"]:.0f} px';dr.text((678,180+i*47),f'Foot {row["leg"]+1}: {description}',font=small,fill='#29c9ee' if reason is None else '#e5e9ee')
dr.text((678,550),'Markers show manually checked tips.',font=small,fill='white');dr.text((678,587),'A visible foot is not always the same',font=small,fill='#bdc7d4');dr.text((678,617),'visible surface point across frames.',font=small,fill='#bdc7d4');dr.text((678,675),'Existing animation kept unchanged.',font=small,fill='#bdc7d4');canvas.save(D/'tracking-diagnostic.jpg')
report['visual_identity_review']='Accepted points inspected at four audit times; no obvious leg switch among accepted feet. Coverage gate fails; no refit.';dump(D/'tracking-evaluation.json',report)
print(json.dumps(dict(rejections=dict(counts),refit=False),indent=2))
