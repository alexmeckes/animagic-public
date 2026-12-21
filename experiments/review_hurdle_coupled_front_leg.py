"""Matched full-body and front-leg comparisons for the coupled repair."""
from pathlib import Path
import json,subprocess,shutil
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_coupled_front_leg';BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_shape_transfer'
def main():
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
 before=json.loads((BASE/'dense/render-audit.json').read_text());after=json.loads((OUT/'dense/render-audit.json').read_text());assert before['camera_center']==after['camera_center'] and before['camera_scale']==after['camera_scale']
 for view in ['side','opposite','quarter']:
  folder=OUT/f'comparison-{view}-frames';folder.mkdir(exist_ok=True)
  for i in range(31):
   im=Image.new('RGB',(1440,740),'#eaf0f7');d=ImageDraw.Draw(im)
   for k,(p,label) in enumerate([(BASE,'BEFORE'),(OUT,'COUPLED PAW + LOWER LEG')]):
    raw=Image.open(p/'dense'/f'candidate-{view}'/f'{i:04}.png');whole=raw.resize((600,500));im.paste(whole,(720*k+60,45));crop=(160,300,395,545) if view!='opposite' else (310,300,560,545);close=ImageOps.contain(raw.crop(crop),(245,180));im.paste(close,(720*k+(720-close.width)//2,525));d.text((720*k+15,14),label,font=font,fill='#192d41')
   d.text((15,709),f'{i/6:.3f}s | {view} view | Fixed camera | Original material and mesh | Morph animation',font=small,fill='#192d41');im.save(folder/f'{i:04}.png')
  subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-vf','fps=24','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/f'comparison-{view}.mp4')],check=True)
  subprocess.run(['ffmpeg','-v','error','-y','-ss','3','-i',str(OUT/f'comparison-{view}.mp4'),'-filter_complex','fps=6,scale=1100:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/f'ending-{view}.gif')],check=True)
  for start,end in [(0,16),(16,31)]:
   sheet=Image.new('RGB',(1440,1280),'#eaf0f7')
   for j,i in enumerate(range(start,end)):
    tile=Image.open(OUT/'dense'/f'candidate-{view}'/f'{i:04}.png').resize((360,300));x=(j%4)*360;y=(j//4)*320;sheet.paste(tile,(x,y+20));ImageDraw.Draw(sheet).text((x+4,y),f'{view}: frame {i}',font=small,fill='black')
   sheet.save(OUT/f'all-poses-{view}-{start:02}.jpg',quality=95)
  subprocess.run(['ffmpeg','-v','error','-i',str(OUT/f'comparison-{view}.mp4'),'-f','null','-'],check=True)
 dest=OUT/'executed-scripts'/Path(__file__).name
 if Path(__file__).resolve()!=dest.resolve():shutil.copy2(Path(__file__),dest)
if __name__=='__main__':main()
