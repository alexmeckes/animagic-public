from pathlib import Path
from PIL import Image,ImageDraw
import cv2,numpy as np,subprocess
root=Path(__file__).resolve().parents[1];out=root/'experiments/out/salvage_walk_crotch_fit';cap=cv2.VideoCapture(str(root/'experiments/out/salvage_walk_first/reference.mp4'));source=[]
while True:
 ok,im=cap.read()
 if not ok:break
 source.append(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize((640,360)))
folder=out/'feet-closeup';folder.mkdir(exist_ok=True)
for t,f in enumerate((np.arange(64)*120/64).astype(int)):
 panels=[('AI source',source[f]),('Previous feet',Image.open(out/'mesh_frames/baseline_side'/f'{t:04d}.png')),('Far foot + seam repair',Image.open(out/'mesh_frames/candidate_side'/f'{t:04d}.png'))];canvas=Image.new('RGB',(1280,320),'white');d=ImageDraw.Draw(canvas)
 for i,(name,im)in enumerate(panels):
  canvas.paste(im.crop((205,185,430,345)).resize((426,280)),(i*426,30));d.text((i*426+8,8),f'{name} | {t/12.8:.2f}s',fill='black')
 canvas.save(folder/f'{t:04d}.png')
for name,rate in [('feet-closeup',12.8),('feet-closeup-slow',6.4)]:subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(rate),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(out/(name+'.mp4'))],check=True)
