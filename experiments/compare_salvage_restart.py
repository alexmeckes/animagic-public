from pathlib import Path
import json,subprocess,cv2
from PIL import Image,ImageDraw,ImageFont
from animagic.stages.motion_quality import sha256
root=Path('experiments/out/salvage_pipeline_restart');out=root/'review';out.mkdir(exist_ok=True)
paths=[]
for view in ['front','side_high']:
 for variant in ['baseline','profile']:
  paths.append(root/('replay_'+variant)/'review'/f'{view}.mp4')
for view in ['front','side_high','opposite']:
 a=root/'replay_baseline/review'/f'{view}.camera.json';b=root/'replay_profile/review'/f'{view}.camera.json'
 assert json.loads(a.read_text())==json.loads(b.read_text())
labels=Image.new('RGBA',(1024,648),(0,0,0,0));d=ImageDraw.Draw(labels);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
for i,label in enumerate(['Fresh baseline / original skin','Experimental profile / original skin','Baseline / side','Experimental profile / side']):
 x,y=i%2*512,i//2*324;d.rectangle((x,y,x+511,y+35),fill='#19202a');d.text((x+10,y+8),label,font=font,fill='white')
labels.save(out/'labels.png')
cmd=['ffmpeg','-v','error','-y']
for p in paths:cmd+=['-i',str(p)]
filters=';'.join(f'[{i}:v]pad=512:324:0:36[v{i}]' for i in range(4))+';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
subprocess.run(cmd+['-i',str(out/'labels.png'),'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'comparison.mp4')],check=True)
subprocess.run(['ffmpeg','-v','error','-y','-i',str(out/'comparison.mp4'),'-vf','setpts=2*PTS','-r','24','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'comparison_half_speed.mp4')],check=True)
sheet=Image.new('RGB',(1280,1215));cap=cv2.VideoCapture(str(out/'comparison.mp4'))
for i,frame in enumerate([84,100,116,132,148,164]):
 cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,img=cap.read();assert ok
 tile=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).resize((640,405));sheet.paste(tile,(i%2*640,i//2*405))
cap.release();sheet.save(out/'comparison_sheet.png')
checks={}
for p in [out/'comparison.mp4',out/'comparison_half_speed.mp4']:
 subprocess.run(['ffmpeg','-v','error','-i',str(p),'-f','null','-'],check=True,capture_output=True)
 info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=duration,nb_frames,r_frame_rate','-of','json',str(p)]))
 checks[str(p)]={'sha256':sha256(p),'decode':'passed','probe':info}
(out/'manifest.json').write_text(json.dumps({'inputs':{str(p):sha256(p) for p in paths},'cameras':'identical','checks':checks,'sampled_frames':[84,100,116,132,148,164]},indent=2)+'\n')
print(out/'comparison.mp4')
