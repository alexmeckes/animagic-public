"""Synchronized source / actual GLB / alternate-view review and media verification."""
from pathlib import Path
import json,sys,subprocess
import cv2
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/pipeline_measurement_gates/fall'


def frames(path):
    cap=cv2.VideoCapture(str(path));images=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        images.append(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
    cap.release();return images


def main():
    s=json.loads((OUT/'result.json').read_text());m=json.loads((Path(s['dir'])/'manifest.json').read_text())
    info=json.loads(Path(m['stages']['inputs']['outputs']['conditioning']).read_text())
    source=frames(s['candidate_export']['source_video']);near=frames(OUT/'mesh-source-camera.mp4');other=frames(OUT/'mesh-other-camera.mp4')
    assert len(source)==120 and len(near)==len(other)==64
    cap=cv2.VideoCapture(s['candidate_export']['source_video']);native_fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    native_indices=[min(len(source)-1,int(i*native_fps/info['source_fps'])) for i in info['selected_indices']]
    folder=OUT/'comparison-frames';folder.mkdir(exist_ok=True);selected=[]
    for t,i in enumerate(native_indices):
        canvas=Image.new('RGB',(1440,310),'#eeeeee');d=ImageDraw.Draw(canvas)
        for k,(label,im) in enumerate([('AI source',source[i]),('Fall output - rejected',near[t]),('Other view - same reconstruction',other[t])]):
            canvas.paste(im.resize((480,270)),(480*k,30));d.text((480*k+8,9),f'{label} | {t/12.8:.2f}s',fill='black')
        canvas.save(folder/f'{t:04d}.png')
        if t in [0,12,24,36,63]:selected.append(canvas)
    sheet=Image.new('RGB',(1440,310*5))
    for i,im in enumerate(selected):sheet.paste(im,(0,310*i))
    sheet.save(OUT/'comparison-phases.jpg')
    validation={}
    for suffix,fps in [('',12.8),('-slow',6.4)]:
        path=OUT/f'comparison{suffix}.mp4'
        subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(path)],check=True)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,duration,r_frame_rate','-of','json',str(path)]))['streams'][0]
        assert int(probe['nb_read_frames'])==64 and abs(float(probe['duration'])-64/fps)<.01
        validation[path.name]=probe
    (OUT/'media-validation.json').write_text(json.dumps(dict(status='passed',media=validation,source_indices=native_indices,conditioning_indices=info['selected_indices'],native_source_fps=native_fps,conditioning_fps=info['source_fps']),indent=2)+'\n')


if __name__=='__main__':main()
