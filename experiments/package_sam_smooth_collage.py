"""Label and combine unchanged smoother action captures into a clear 2x2 video."""
from pathlib import Path
import json,hashlib,subprocess
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent/'out/salvage_sam_game_suite_smooth'
canvas=Image.new('RGB',(1280,960),'#182330');d=ImageDraw.Draw(canvas)
font=lambda size:ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',size)
d.text((24,12),'SALVAGE  /  SMOOTHED ACTIONS',font=font(29),fill='#f6f8fc')
d.text((24,49),'Four animations together  ·  Normal speed  ·  Game-engine playback',font=font(17),fill='#b7c6d8')
titles=[('WALK','Continuous loop'),('RUN','Continuous loop'),('JUMP IN PLACE','Crouch / jump / land'),('USE CONSOLE','Reach / hold / return')]
for i,(title,description) in enumerate(titles):
 x=i%2*640;y=80+i//2*420
 d.rectangle((x,y,x+639,y+59),fill='#263849')
 d.text((x+20,y+7),title,font=font(25),fill='#f4f7fb')
 d.text((x+20,y+36),description,font=font(16),fill='#b5d6d2')
d.text((20,933),'Jump / use replay after a brief pause.',font=font(16),fill='#c3cedb')
d.text((880,933),'Foot / hand contact cleanup pending',font=font(16),fill='#efd191')
canvas.save(O/'collage-layout.png')
cmd=['ffmpeg','-y','-v','error','-framerate','60','-loop','1','-i',str(O/'collage-layout.png')]
for action in ['walk','run','jump','use']:cmd+=['-i',str(O/f'collage-{action}.avi')]
filters=[];previous='0:v'
for i,(x,y) in enumerate([(0,140),(640,140),(0,560),(640,560)],1):
 name=f'v{i}';filters.append(f'[{previous}][{i}:v]overlay={x}:{y}:shortest=1[{name}]');previous=name
filters.append(f'[{previous}]fps=60,format=yuv420p[out]')
subprocess.run(cmd+['-filter_complex',';'.join(filters),'-map','[out]','-an','-t','10','-r','60','-c:v','libx264','-crf','18','-movflags','+faststart',str(O/'smooth-collage.mp4')],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-ss','1.7','-i',str(O/'smooth-collage.mp4'),'-frames:v','1',str(O/'smooth-collage.jpg')],check=True)
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=width,height,avg_frame_rate,nb_frames','-show_entries','format=duration','-of','json',str(O/'smooth-collage.mp4')]))
assert probe['streams'][0]['avg_frame_rate']=='60/1'
assert probe['streams'][0]['nb_frames']=='600'
p=O/'collage-manifest.json';record=json.loads(p.read_text());record['video']=probe;record['artifacts']={f:hashlib.sha256((O/f).read_bytes()).hexdigest() for f in ['smooth-collage.mp4','smooth-collage.jpg','collage-layout.png']};p.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(probe))
