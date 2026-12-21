from pathlib import Path
import subprocess,json,cv2
from PIL import Image,ImageDraw,ImageFont
from animagic.stages.motion_quality import sha256
root=Path('experiments/out/salvage_direct_run');out=root/'review';out.mkdir(exist_ok=True)
new=root/'anatomical/run/retained_mesh/review';old=Path('experiments/out/salvage_motion_prior/source_completion/anchored/review')
for view in ['front','side_high','opposite']:
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(new/f'{view}.mp4'),'-vf','trim=end_frame=84,setpts=PTS-STARTPTS','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/f'{view}_loop.mp4')],check=True)
 assert json.loads((new/f'{view}.camera.json').read_text())==json.loads((old/f'{view}.camera.json').read_text())
paths=[old/'front.mp4',out/'front_loop.mp4',old/'side_high.mp4',out/'side_high_loop.mp4']
labels=Image.new('RGBA',(1024,648),(0,0,0,0));d=ImageDraw.Draw(labels);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
for i,label in enumerate(['Previous reconstruction','Direct run / fresh rig (diagnostic)','Previous / side','Direct run / side']):
 x,y=i%2*512,i//2*324;d.rectangle((x,y,x+511,y+35),fill='#19202a');d.text((x+10,y+8),label,font=font,fill='white')
labels.save(out/'labels.png');cmd=['ffmpeg','-v','error','-y']
for p in paths:cmd+=['-stream_loop','-1','-i',str(p)]
filters=';'.join(f'[{i}:v]fps=60,pad=512:324:0:36[v{i}]' for i in range(4))+';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324[grid];[grid][4:v]overlay=0:0[out]'
subprocess.run(cmd+['-i',str(out/'labels.png'),'-filter_complex',filters,'-map','[out]','-t','3.5','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'comparison.mp4')],check=True)
subprocess.run(['ffmpeg','-v','error','-y','-i',str(out/'comparison.mp4'),'-vf','setpts=2*PTS','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'comparison_half_speed.mp4')],check=True)
sheet=Image.new('RGB',(1280,1215));cap=cv2.VideoCapture(str(out/'comparison.mp4'))
for i,frame in enumerate([0,14,28,42,56,70]):
 cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,img=cap.read();assert ok
 sheet.paste(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).resize((640,405)),(i%2*640,i//2*405))
cap.release();sheet.save(out/'comparison_sheet.png')
for p in [out/'comparison.mp4',out/'comparison_half_speed.mp4',out/'opposite_loop.mp4']:
 subprocess.run(['ffmpeg','-v','error','-i',str(p),'-f','null','-'],check=True,capture_output=True)
(out/'manifest.json').write_text(json.dumps({'inputs':{str(p):sha256(p) for p in paths},'outputs':{str(p):sha256(p) for p in out.glob('*.mp4')},'cameras':'identical','timing':'Each animation retains native cadence; no phase alignment or source fidelity claim. Direct run videos omit the duplicate closure key.','decode':'passed','sampled_comparison_frames':[0,14,28,42,56,70]},indent=2)+'\n')
