"""Show missing orientation explicitly; do not turn sparse detections into motion."""
from pathlib import Path
import json,subprocess
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont,ImageOps
from dog_torso_heading import OUT,ROOT,MODEL,BANK,CASES,normalize

def font(n,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)
def place(im,path,box):
 a=Image.open(path).convert('RGBA');a.thumbnail(box[2:],Image.Resampling.LANCZOS);im.paste(a,(box[0]+(box[2]-a.width)//2,box[1]+(box[3]-a.height)//2),a)
bank=json.loads((BANK/'manifest.json').read_text());data={n:json.loads((OUT/f'{n}-heading.json').read_text())['rows'] for n in CASES}
old=ROOT/'experiments/out/dog_ai_hop_heading';frames=OUT/'comparison-frames';frames.mkdir(exist_ok=False)
trajectory=json.loads((MODEL/'image-space-trajectory.json').read_text())['records'];centers=np.array([r['original_silhouette_center_xy'] for r in trajectory]);times=[r['source_frame'] for r in trajectory]
cap=cv2.VideoCapture(str(MODEL/'source.mp4'))
for i in range(121):
 ok,bgr=cap.read();assert ok;k=i//4;row=data['ai'][k]
 center=[float(np.interp(i,times,centers[:,j])) for j in range(2)];w,h=1156,917;matrix=np.array([[1,0,center[0]-w/2],[0,1,center[1]-h/2]],np.float32)
 crop=cv2.warpAffine(bgr,matrix,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE);left=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
 im=Image.new('RGB',(1440,800),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,1440,98),fill='#15283b')
 d.text((26,16),'Torso-only tracking: reject missing evidence',font=font(34,True),fill='white')
 d.text((26,62),'8 / 31 AI frames pass the feature checks. The jump remains unresolved; no angles are filled in.',font=font(22),fill='#c3d6e8')
 for j,(title,sub) in enumerate([('AI VIDEO','Existing hop — tracked crop'),('PREVIOUS TRACKER','Static whole-body comparison'),('TORSO FEATURES','Heading only where supported')]):
  x=12+j*476;d.rounded_rectangle((x,112,x+464,655),radius=13,fill='#f9fbfd');d.text((x+18,131),title,font=font(25,True),fill='#142d46');d.text((x+18,168),sub,font=font(20),fill='#486078')
 left=ImageOps.contain(left,(440,365),Image.Resampling.LANCZOS);im.paste(left,(24+(440-left.width)//2,220+(365-left.height)//2))
 place(im,old/f'heading-only/{k:04d}.png',(500,207,440,390))
 d.text((510,612),'Wrong-way turn at 2.67–2.83 s',font=font(20),fill='#993f2c')
 if row['accepted']:
  b=bank[row['best_candidate']['index']];place(im,BANK/b['file'],(976,210,440,385))
  d.text((984,598),f'{row["absolute_yaw_degrees"]}°  |  {row["best_candidate"]["inliers"]} torso matches',font=font(22,True),fill='#19604a')
  d.text((984,629),'Experimental observation',font=font(18),fill='#486078')
 else:
  d.rounded_rectangle((1001,297,1391,481),radius=16,fill='#f2e7d4');d.text((1024,335),'NO RELIABLE MATCH',font=font(27,True),fill='#885a18');d.text((1025,382),'Too little consistent torso evidence',font=font(20),fill='#885a18');d.text((1025,414),'No held or interpolated angle',font=font(20),fill='#885a18')
  d.text((984,614),'Unresolved frame — not animation',font=font(21),fill='#885a18')
 d.text((30,614),f'{i/24:.2f} s  |  Source: 24 fps',font=font(20),fill='#486078')
 d.text((25,684),'Torso evidence',font=font(22),fill='#142d46')
 for j,r in enumerate(data['ai']):
  x=229+j*37;col='#438c72' if r['accepted'] else '#cfb987';d.rectangle((x,680,x+28,710),fill=col,outline='#142d46' if j==k else col,width=3)
 d.text((25,733),'Model panels show facing direction only: unchanged rest pose, no recovered jump or skeleton.',font=font(23),fill='#142d46')
 d.text((25,768),'Incomplete result. Original torn ActionMesh recovery remains rejected. No new GPU inference.',font=font(20),fill='#885a18')
 im.save(frames/f'{i:04d}.png')
cap.release()
for case,folder in CASES.items():
 for start in [0,8,16,24]:
  sheet=Image.new('RGB',(1440,1120),'#e7edf4');d=ImageDraw.Draw(sheet)
  for n,k in enumerate(range(start,min(start+8,31))):
   r=data[case][k];x=n%2*720;y=n//2*280
   d.text((x+9,y+4),f'{case} f{k:02d} / {k/6:.2f}s — '+('supported' if r['accepted'] else 'NO MATCH'),font=font(19,True),fill='#142d46')
   rgb,_,_=normalize(folder/f'{k:04d}.png');pic=Image.fromarray(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB));pd=ImageDraw.Draw(pic)
   if r['accepted']:
    for u,v in r['best_candidate']['source_points']:pd.ellipse((u-4,v-4,u+4,v+4),fill='#00ef99',outline='black')
   pic.thumbnail((340,235));sheet.paste(pic,(x+5+(340-pic.width)//2,y+35))
   if r['accepted']:
    b=bank[r['best_candidate']['index']];place(sheet,BANK/b['file'],(x+365,y+35,350,235))
   else:d.text((x+393,y+115),'NO RELIABLE MATCH',font=font(22,True),fill='#885a18')
  sheet.save(OUT/f'review-{case}-{start:02d}.jpg',quality=92)
Image.open(frames/'0068.png').save(OUT/'comparison-still.png')
subprocess.run(['ffmpeg','-v','error','-y','-framerate','24','-i',str(frames/'%04d.png'),'-frames:v','121','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'torso-heading.mp4')],check=True)
subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/'torso-heading.mp4'),'-filter_complex','fps=12,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'torso-heading.gif')],check=True)
subprocess.run(['ffmpeg','-v','error','-i',str(OUT/'torso-heading.mp4'),'-f','null','-'],check=True)
print('Packaged explicit gaps, old failure and all 62 native source/heading pairs.')
