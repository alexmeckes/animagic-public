"""Synchronized actual-GLB comparisons; preserve each control's provenance."""
import json,subprocess,cv2
from PIL import Image,ImageDraw,ImageFont
from experiments.exp_salvage_seam_compression import OUT,BASE,dump
from animagic.stages.motion_quality import sha256


def compare(name,folders,labels,*,out_dir=None):
    output = OUT if out_dir is None else out_dir
    paths=[folder/f'{view}.mp4' for view in ['side_high','opposite'] for folder in folders]
    cols=len(folders);width=512*cols;labels_img=Image.new('RGBA',(width,648),(0,0,0,0));d=ImageDraw.Draw(labels_img);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    for i in range(len(paths)):
        x=i%cols*512;y=i//cols*324;d.rectangle((x,y,x+511,y+35),fill='#19202a');d.text((x+8,y+8),labels[i%cols]+' / '+('A' if i<cols else 'B'),font=font,fill='white')
    overlay=output/(name+'_labels.png');labels_img.save(overlay);cmd=['ffmpeg','-v','error','-y']
    for p in paths:cmd+=['-stream_loop','-1','-i',str(p)]
    count=len(paths);filters=';'.join(f'[{i}:v]fps=60,pad=512:324:0:36[v{i}]' for i in range(count))
    filters+=';'+''.join(f'[v{i}]' for i in range(count))+f'xstack=inputs={count}:layout='+'|'.join(f'{i%cols*512}_{i//cols*324}' for i in range(count))+f'[grid];[grid][{count}:v]overlay=0:0[out]'
    video=output/(name+'.mp4');subprocess.run(cmd+['-i',str(overlay),'-filter_complex',filters,'-map','[out]','-t','4.2','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True)
    sheet=Image.new('RGB',(width,972));cap=cv2.VideoCapture(str(video))
    for i,f in enumerate([0,7,14,21,28,35]):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok;sheet.paste(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).resize((width//2,324)),(i%2*(width//2),i//2*324))
    cap.release();sheet.save(output/(name+'_sheet.png'))
    subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True,capture_output=True)
    dump(output/(name+'_manifest.json'),{'inputs':{str(p):sha256(p) for p in paths},'video_sha256':sha256(video),'scope':'Same source animation, fixed cameras, actual reimported GLBs; 84 unique frames repeated three times; four influences, triangle/corner transfer. No engine or subframe check.'})

if __name__ == '__main__':
    compare('seam_comparison',[BASE/'post_four/animation/retained_mesh/review',OUT/'seam_top4/animation/retained_mesh/review',OUT/'seam_fit4/animation/retained_mesh/review'],['Old voxel processing','Seam-aware / top four','Seam-aware / fitted four'])
    compare('compression_comparison',[BASE/'raw_four/animation/retained_mesh/review',OUT/'raw_fit4/animation/retained_mesh/review'],['Raw / top four','Raw / fitted four'])
