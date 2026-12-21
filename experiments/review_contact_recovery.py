"""Source/baseline/best exported-mesh comparison at native source timing."""
from pathlib import Path
import sys,json,subprocess
import cv2
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/salvage_contact_recovery'
RAW=ROOT/'experiments/out/pipeline_measurement_gates/fall'


def read(path):
    c=cv2.VideoCapture(str(path));fps=c.get(cv2.CAP_PROP_FPS);frames=[]
    while True:
        ok,a=c.read()
        if not ok:break
        frames.append(Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)))
    c.release();return frames,fps


def main():
    s=json.loads((OUT/'result.json').read_text())
    source,source_fps=read(s['candidate_export']['source_video'])
    assert len(source)==120 and source_fps==24
    for view,filename in [('source','comparison'),('other','other-view')]:
        before,rate=read(RAW/f'mesh-{view}-camera.mp4');after,fps=read(OUT/f'mesh-{view}-camera.mp4')
        assert len(before)==64 and len(after)==120 and fps==24
        folder=OUT/f'{filename}-frames';folder.mkdir(exist_ok=True);phase=[]
        for t in range(120):
            old_index=min(len(before)-1,int(t*rate/24+.5))
            if view=='source':panels=[('AI source',source[t]),('Before: root-relative output',before[old_index]),('Root and contact recovery',after[t])]
            else:panels=[('AI source',source[t]),('Before: alternate view',before[old_index]),('Recovery: alternate view',after[t])]
            im=Image.new('RGB',(1440,310),'#eeeeee');d=ImageDraw.Draw(im)
            for k,(label,panel) in enumerate(panels):
                im.paste(panel.resize((480,270)),(480*k,30));d.text((480*k+8,9),f'{label} | {t/24:.2f}s',fill='black')
            im.save(folder/f'{t:04d}.png')
            if t in [0,30,38,53,72,113]:phase.append(im)
        sheet=Image.new('RGB',(1440,len(phase)*310))
        for i,im in enumerate(phase):sheet.paste(im,(0,i*310))
        sheet.save(OUT/f'{filename}-phases.jpg')
        for suffix,fps in [('',24),('-slow',12)]:
            subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/f'{filename}{suffix}.mp4')],check=True)
    reports={}
    for p in [OUT/'comparison.mp4',OUT/'comparison-slow.mp4',OUT/'other-view.mp4',OUT/'other-view-slow.mp4']:
        r=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=duration,nb_read_frames,width,height,r_frame_rate','-of','json',str(p)]))['streams'][0]
        assert int(r['nb_read_frames'])==120
        assert abs(float(r['duration'])-(10 if 'slow' in p.name else 5))<.01
        reports[p.name]=r
    (OUT/'media-validation.json').write_text(json.dumps(dict(status='passed',files=reports,source_mapping='native120frames24fps; old64frame render sampled by time, final frame held after its final key'),indent=2)+'\n')


if __name__=='__main__':main()
