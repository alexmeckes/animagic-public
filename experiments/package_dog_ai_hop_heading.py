"""Show frozen tracker failure, separating orientation display from recovered motion."""
from pathlib import Path
import json,subprocess
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_ai_hop_heading';SOURCE=ROOT/'experiments/out/dog_actionmesh_turn_hop'
def font(size,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)
def place(im,path,box):
 a=Image.open(path).convert('RGBA');a.thumbnail(box[2:],Image.Resampling.LANCZOS);im.paste(a,(box[0]+(box[2]-a.width)//2,box[1]+(box[3]-a.height)//2),a)
heading=json.loads((OUT/'heading.json').read_text());y=np.array(heading['relative_yaw_degrees'])
trajectory=json.loads((SOURCE/'image-space-trajectory.json').read_text())['records'];centers=np.array([r['original_silhouette_center_xy'] for r in trajectory]);times=[r['source_frame'] for r in trajectory]
frames=OUT/'comparison-frames';frames.mkdir(exist_ok=False);cap=cv2.VideoCapture(str(SOURCE/'source.mp4'))
for i in range(121):
 ok,bgr=cap.read();assert ok;k=i//4
 center=[float(np.interp(i,times,centers[:,j])) for j in range(2)];w,h=1156,917
 matrix=np.array([[1,0,center[0]-w/2],[0,1,center[1]-h/2]],np.float32)
 crop=cv2.warpAffine(bgr,matrix,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
 left=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
 im=Image.new('RGB',(1440,920),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,1440,96),fill='#15283b')
 d.text((28,15),'AI-hop test: the heading tracker breaks during the jump',font=font(30,True),fill='white')
 d.text((28,58),'Unchanged estimator from the successful control. No new GPU recovery or video generation.',font=font(22),fill='#c0d4e7')
 for x,title,subtitle in [(18,'AI-GENERATED VIDEO','Existing turning hop — tracked crop'),(732,'ESTIMATED HEADING ONLY','Original mesh in rest pose — legs are NOT animated')]:
  d.rounded_rectangle((x,110,x+690,668),radius=15,fill='#f9fbfd');d.text((x+18,126),title,font=font(26,True),fill='#142d46');d.text((x+18,165),subtitle,font=font(22),fill='#435b72')
 left=ImageOps.contain(left,(654,414),Image.Resampling.LANCZOS);im.paste(left,(36+(654-left.width)//2,211+(414-left.height)//2))
 place(im,OUT/f'heading-only/{k:04d}.png',(750,204,654,421))
 d.text((36,632),f'{i/24:.2f} s  |  Source: 24 fps',font=font(21),fill='#435b72')
 d.text((750,632),'Heading: 6 fps, held between samples',font=font(21),fill='#435b72')
 note='Head and crouch motion disturb the body-heading estimate.' if k<15 else ('FAIL: body turns away while the source shows its front.' if k<18 else ('FAIL: estimate snaps back toward the right-facing finish.' if k<21 else 'Ending faces roughly correctly, but still wobbles.'))
 d.text((28,693),note,font=font(25,True),fill='#973e27')
 # Unwrapped angle is intentional: the wrong turn path must not be hidden modulo 360.
 x0,x1,y0,y1=225,1396,752,847;lo=-250;hi=50
 for val in [0,-100,-200]:
  py=y1-(val-lo)/(hi-lo)*(y1-y0);d.line((x0,py,x1,py),fill='#bfccd9');d.text((x0-61,py-9),f'{val}°',font=font(16),fill='#435b72')
 pts=[(x0+j/30*(x1-x0),y1-(v-lo)/(hi-lo)*(y1-y0)) for j,v in enumerate(y)];d.line(pts,fill='#ae4431',width=3)
 px,py=pts[k];d.ellipse((px-6,py-6,px+6,py+6),fill='#15283b')
 d.text((28,767),'Inferred turn',font=font(21),fill='#142d46');d.text((28,798),f'{y[k]:+.1f}°',font=font(26,True),fill='#973e27')
 d.text((28,875),'REJECTED heading candidate. No calibrated angle truth; the original torn ActionMesh recovery remains rejected.',font=font(20),fill='#973e27')
 im.save(frames/f'{i:04d}.png')
cap.release()
for start in [0,8,16,24]:
 im=Image.new('RGB',(1440,1120),'#e7edf4');d=ImageDraw.Draw(im)
 for n,k in enumerate(range(start,min(start+8,31))):
  x=n%2*720;yy=n//2*280
  d.text((x+10,yy+5),f'f{k:02d} / {k/6:.2f}s | AI pixels versus heading-only model',font=font(18),fill='#142d46')
  place(im,SOURCE/f'input/{k:04d}.png',(x+5,yy+32,350,235));place(im,OUT/f'heading-only/{k:04d}.png',(x+365,yy+32,350,235))
 im.save(OUT/f'review-{start:02d}.jpg',quality=92)
Image.open(frames/'0064.png').save(OUT/'comparison-still.png')
subprocess.run(['ffmpeg','-v','error','-y','-framerate','24','-i',str(frames/'%04d.png'),'-frames:v','121','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'ai-hop-heading.mp4')],check=True)
subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/'ai-hop-heading.mp4'),'-filter_complex','fps=12,scale=1100:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'ai-hop-heading.gif')],check=True)
subprocess.run(['ffmpeg','-v','error','-i',str(OUT/'ai-hop-heading.mp4'),'-f','null','-'],check=True)
print('Packaged frozen failure, source at 24 fps / heading at 6 fps; no invented in-between motion.')
