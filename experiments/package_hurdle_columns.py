"""One synchronized two-column comparison, with a same-view mesh reveal."""
from pathlib import Path
import json,hashlib,shutil,subprocess
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_columns';SRC=ROOT/'experiments/out/dog_actionmesh_hurdle_shape';PREV=ROOT/'experiments/out/dog_actionmesh_hurdle_showcase'
def font(n,b=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',n)
def main():
 (OUT/'frames').mkdir(exist_ok=False);records=json.loads((SRC/'image-space-trajectory.json').read_text())['records'];times=[r['source_frame'] for r in records];centers=np.array([r['original_silhouette_center_xy'] for r in records]);cap=cv2.VideoCapture(str(SRC/'source.mp4'));bg='#0d1522';white='#f1f5fb';gray='#9cacbd';pink='#ff79cc';teal='#59dfcf'
 for i in range(121):
  ok,frame=cap.read();assert ok
  center=(float(np.interp(i,times,centers[:,0])),float(np.interp(i,times,centers[:,1])));w,h=724,547;M=np.array([[1,0,center[0]-w/2],[0,1,center[1]-h/2]],dtype=np.float32);crop=cv2.warpAffine(frame,M,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE);left=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
  beauty=Image.open(PREV/'beauty'/f'{i:04}.png').convert('RGB');wire=Image.open(OUT/'wire'/f'{i:04}.png').convert('RGB');right=beauty.copy()
  # One viewport: textured and real-edge views align pixel-for-pixel.
  right.paste(wire.crop((450,0,900,680)),(450,0));ImageDraw.Draw(right).line((450,0,450,680),fill='#59dfcf',width=2)
  im=Image.new('RGB',(1440,820),bg);d=ImageDraw.Draw(im);d.text((40,24),'AI video → 3D animation',font=font(30,True),fill=white)
  for x,title,sub,col in [(40,'AI-GENERATED VIDEO','Source footage',pink),(750,'OUR 3D ANIMATION','Original mesh + materials',teal)]:
   d.rectangle((x,88,x+5,151),fill=col);d.text((x+19,86),title,font=font(32,True),fill=col);d.text((x+19,128),sub,font=font(23),fill=gray)
  for x,p in [(40,left),(750,right)]:
   p=ImageOps.contain(p,(650,540),Image.Resampling.LANCZOS);im.paste(p,(x+(650-p.width)//2,177+(540-p.height)//2))
  d.text((40,735),'Tracked crop • Same moment in the clip',font=font(22),fill=gray)
  d.text((750,735),'TEXTURE',font=font(22,True),fill=white);d.text((1080,735),'ACTUAL MESH',font=font(22,True),fill=teal)
  d.text((750,775),'Morph animation • Exported GLB',font=font(21),fill=gray)
  im.save(OUT/'frames'/f'{i:04}.png')
 cap.release()
 subprocess.run(['ffmpeg','-v','error','-y','-framerate','24','-i',str(OUT/'frames/%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'ai-video-and-3d-mesh.mp4')],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/'ai-video-and-3d-mesh.mp4'),'-filter_complex','fps=12,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'ai-video-and-3d-mesh.gif')],check=True)
 subprocess.run(['ffmpeg','-v','error','-i',str(OUT/'ai-video-and-3d-mesh.mp4'),'-f','null','-'],check=True)
 (OUT/'executed-scripts').mkdir(exist_ok=True)
 for n in ['render_hurdle_columns.py','package_hurdle_columns.py']:shutil.copy2(ROOT/'experiments'/n,OUT/'executed-scripts'/n)
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 (OUT/'presentation-review.json').write_text(json.dumps(dict(request='Two columns: AI video beside our animation; show actual structure.',layout='Two synchronized columns, fixed matching output camera, textured/wire split on the same animated mesh.',source='Original RGB video, fixed724x547 tracked crop; source-relative timing preserved. Centers interpolated from saved trajectory; edge padding replicates boundary pixels.',source_sha256=sha(SRC/'source.mp4'),asset='Existing repaired GLB, reimported and rendered; no motion changes.',asset_sha256=sha(ROOT/'experiments/out/dog_actionmesh_hurdle_landing_repair/dense/dog-dense-transfer.glb'),representation='Morph-target mesh; no bone skeleton. No game-engine test or game-ready claim.',frames=121,fps=24,video_decoded=True,hashes={p.name:sha(p) for p in OUT.glob('*') if p.suffix in ['.mp4','.gif']}),indent=2)+'\n')
if __name__=='__main__':main()
