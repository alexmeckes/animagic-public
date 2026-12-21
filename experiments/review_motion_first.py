"""Native-time source/mannequin/character videos, phase sheets and media audit."""
from pathlib import Path
import json,subprocess
import cv2
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/motion_first_diagnostic'
def frames(path):
 c=cv2.VideoCapture(str(path));fps=c.get(cv2.CAP_PROP_FPS);images=[]
 while True:
  ok,im=c.read()
  if not ok:break
  images.append(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
 c.release();return images,fps
report={}
for case in ['known_run','decoded_fall','recovered_fall']:
 source=ROOT/('experiments/out/salvage_run_control/reference/source_run.mp4' if case=='known_run' else 'experiments/out/salvage_goofy_fall/reference.mp4')
 src,sfps=frames(source)
 for view in ['front','other']:
  rendered,rfps=frames(OUT/case/f'{view}.mp4');folder=OUT/case/f'{view}_comparison';folder.mkdir(exist_ok=True)
  T=84 if case=='known_run' else 120;fps=24
  assert len(rendered)==(64 if case=='decoded_fall' else T)
  selected=[]
  phases=[0,3,7,11] if case=='known_run' else [0,8,30,53]
  for t in range(T):
   ri=min(len(rendered)-1,int(t*rfps/fps+.5));si=min(len(src)-1,int(t*sfps/fps+.5))
   im=Image.new('RGB',(1280,570),'#ececec');d=ImageDraw.Draw(im)
   im.paste(rendered[ri],(320,30));im.paste(src[si].resize((320,180)),(0,160))
   d.text((10,12),('Known 3D run source' if case=='known_run' else 'AI fall source')+f' | {t/fps:.2f}s',fill='black')
   d.text((335,12),'Human-proportion rigid proxy' if view=='front' else 'Current SkinTokens rig',fill='black');d.text((905,12),'Current SkinTokens rig' if view=='front' else 'Human-proportion rigid proxy',fill='black')
   d.text((10,360),'Known run control' if case=='known_run' else 'Cached target-conditioned motion',fill='black')
   if case!='known_run':d.text((10,380),'Not independent human inference',fill='black')
   im.save(folder/f'{t:04d}.png')
   if t in phases:selected.append(im)
  sheet=Image.new('RGB',(1280,570*len(selected)))
  for k,im in enumerate(selected):sheet.paste(im,(0,k*570))
  sheet.save(OUT/case/f'{view}-phases.jpg')
  for suffix,rate in [('',fps),('-slow',fps/2)]:
   dest=OUT/case/f'{view}-comparison{suffix}.mp4'
   subprocess.run(['ffmpeg','-v','error','-y','-framerate',str(rate),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(dest)],check=True)
   z=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,duration,r_frame_rate','-of','json',str(dest)]))['streams'][0]
   assert int(z['nb_read_frames'])==T and abs(float(z['duration'])-T/rate)<.01;report[str(dest)]=z
(OUT/'media-validation.json').write_text(json.dumps(report,indent=2)+'\n')
