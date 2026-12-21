"""Preserve the failed wrist-limit trial and provide a matched before/after."""
from pathlib import Path
import json,hashlib,subprocess,shutil,time
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_front_paw_bend';BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_shape_transfer'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23)
 baseline=json.loads((BASE/'dense/render-audit.json').read_text());candidate=json.loads((OUT/'dense/render-audit.json').read_text());assert baseline['camera_center']==candidate['camera_center'] and baseline['camera_scale']==candidate['camera_scale']
 folder=OUT/'comparison-frames';folder.mkdir(exist_ok=True)
 for i in range(31):
  im=Image.new('RGB',(1200,700),'#eaf0f7');d=ImageDraw.Draw(im)
  for k,(p,label) in enumerate([(BASE,'BEFORE'),(OUT,'TEST: less curl, wrist crease remains')]):
   raw=Image.open(p/'dense/candidate-quarter'/f'{i:04}.png');whole=ImageOps.contain(raw,(590,450));im.paste(whole,(600*k+(600-whole.width)//2,40));close=raw.crop((180,335,390,540)).resize((220,215));im.paste(close,(600*k+190,455));d.text((600*k+12,12),label,font=font,fill='#192d41')
  d.text((12,672),f'{i/6:.3f}s | Diagnostic only: not promoted | Same camera and source motion',font=font,fill='#192d41');im.save(folder/f'{i:04}.png')
 subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'comparison.mp4')],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-ss','3','-i',str(OUT/'comparison.mp4'),'-filter_complex','fps=6,scale=1000:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'ending-comparison.gif')],check=True)
 for view in ['side','opposite','quarter']:
  selected=[8,9,10,11,14,20,21,22];sheet=Image.new('RGB',(1440,1280),'#eaf0f7')
  for j,i in enumerate(selected):
   for k,p in enumerate([BASE,OUT]):
    im=Image.open(p/'dense'/f'candidate-{view}'/f'{i:04}.png').resize((360,300));x=(j%2)*720+k*360;y=(j//2)*320;sheet.paste(im,(x,y+20));ImageDraw.Draw(sheet).text((x+4,y),f'{i}: {"before" if k==0 else "test"}',font=font,fill='black')
  sheet.save(OUT/f'changed-poses-{view}.jpg',quality=95)
 if not (OUT/'fit.log').exists():shutil.copy2('/tmp/hurdle-paw-fit.log',OUT/'fit.log')
 for name in ['repair_hurdle_front_paw_bend.py','review_hurdle_front_paw_bend.py']:
  shutil.copy2(ROOT/'experiments'/name,OUT/'executed-scripts'/name)
if __name__=='__main__':main()
