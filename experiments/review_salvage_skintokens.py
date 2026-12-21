"""Package synchronized, actual-GLB textured previews for human review."""
from pathlib import Path
import json,subprocess,cv2
from PIL import Image,ImageDraw,ImageFont
from experiments.evaluate_salvage_skintokens import OUT,dump
from animagic.stages.motion_quality import sha256
paths=[OUT/n/'animation/retained_mesh/review'/f'{view}.mp4' for n in ['raw_four','post_four'] for view in ['side_high','opposite']]
labels=Image.new('RGBA',(1024,648),(0,0,0,0));d=ImageDraw.Draw(labels);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
for i,label in enumerate(['Raw SkinTokens / side A','Raw SkinTokens / side B','Voxel postprocess / side A','Voxel postprocess / side B']):
    x=i%2*512;y=i//2*324;d.rectangle((x,y,x+511,y+35),fill='#19202a');d.text((x+10,y+8),label,font=font,fill='white')
labels.save(OUT/'textured_labels.png');cmd=['ffmpeg','-v','error','-y']
for p in paths:cmd+=['-stream_loop','-1','-i',str(p)]
filters=';'.join(f'[{i}:v]fps=60,pad=512:324:0:36[v{i}]' for i in range(4))+';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324[grid];[grid][4:v]overlay=0:0[out]'
subprocess.run(cmd+['-i',str(OUT/'textured_labels.png'),'-filter_complex',filters,'-map','[out]','-t','4.2','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'textured_comparison.mp4')],check=True)
cap=cv2.VideoCapture(str(OUT/'textured_comparison.mp4'));sheet=Image.new('RGB',(1024,972))
for i,frame in enumerate([0,7,14,21,28,35]):
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,img=cap.read();assert ok;sheet.paste(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).resize((512,324)),(i%2*512,i//2*324))
cap.release();sheet.save(OUT/'textured_sheet.png')
subprocess.run(['ffmpeg','-v','error','-i',str(OUT/'textured_comparison.mp4'),'-f','null','-'],check=True,capture_output=True)
dump(OUT/'textured_manifest.json',{'inputs':{str(p):sha256(p) for p in paths},'video_sha256':sha256(OUT/'textured_comparison.mp4'),
    'scope':'Actual exported/reimported GLBs, identical cameras and motion, four weights per vertex. Postprocessing uses verified index transfer, not the failing upstream nearest-copy transfer. 84 unique frames repeated three times; no engine/subframe check.'})
