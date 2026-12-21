"""Select and export a complete cycle from the exact-track fox diagnostic."""
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from animagic import bvh, vcache
from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.stages.cleanup import motion_vertices
from animagic.stages.export import export_skeletal
from animagic.stages.fit import build_bvh
from animagic.stages.playback import find_locomotion_loop, seam_report, settled_end
from experiments.exp_sv4d_fox import data, dump

OUT = Path('experiments/out/loop_boundary')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rig,_,_ = data()
    z = np.load('experiments/out/exact_tracks/two_full_data_only_1000/pass2.npz')
    v = motion_vertices(rig,z['R'],z['t']); fps = 12
    dom = rig.weights.argmax(1)
    feet = [np.where(dom==b)[0] for b in [6,10,15,20]]
    selection = find_locomotion_loop(v,fps,rig.diag,feet)
    assert selection['passed'], selection
    start,end = selection['start'],selection['end_exclusive']
    core_R,core_t = z['R'][start:end],z['t'][start:end]
    # Closure key is kept for continuous GLB interpolation but is not a video frame.
    R,t = np.concatenate([core_R,core_R[:1]]),np.concatenate([core_t,core_t[:1]])
    bvh.write(build_bvh(rig,R,t,fps),OUT/'walk_loop_closed.bvh')
    np.savez_compressed(OUT/'loop.npz',R=core_R,t=core_t,fps=fps)
    report = {'selection':selection, 'original_seam':seam_report(v,rig.diag),
              'one_shot_stop_check_on_walking_clip':settled_end(v,fps,rig.diag),
              'playback':{'mode':'loop','validated':True,'duration_seconds':len(core_R)/fps,
                          'video_frames':len(core_R),'glb_keys':len(R),'first_key_seconds':0,
                          'repeat':True,'closure_key_excluded_from_video':True},
              'source':'exact-track oracle fox reconstruction; not a generated-video quality claim'}
    videos = []
    for view in ['v0','v180']:
        folder = OUT/view
        res = export_skeletal(Settings(preview_size=384),Path('runs/fox/rig/rigged.glb'),
            OUT/'walk_loop_closed.bvh',folder,camera_json=Path('experiments/out/sv4d_fox/cameras.json'),
            camera_view=view,follow_root=False,bake_npz=folder/'bake.npz',log_dir=folder/'logs',loop=True)
        expected = motion_vertices(rig,R,t)
        baked = vcache.load(folder/'bake.npz')['verts']
        error = float(np.linalg.norm(baked-expected,axis=-1).max()/rig.diag*100)
        assert error < .001
        report[view] = {'export':res,'bake_max_error_pct_diag':error}
        videos += [Path('experiments/out/exact_tracks/review/data_only')/view/'preview.mp4',folder/'preview.mp4']
        print('Exported closed loop',view,flush=True)
    glb = OUT/'v180/animated.glb'
    raw = glb.read_bytes(); length = struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:20+length])
    times = [doc['accessors'][s['input']] for a in doc['animations'] for s in a['samplers']]
    first = min(a['min'][0] for a in times); last = max(a['max'][0] for a in times)
    assert abs(first) < 1e-7 and abs(last-len(core_R)/fps) < 1e-6
    run_script(Settings(),'bake_vertices',input=str(glb),out=str(OUT/'reimport.npz'),
               start=0,end=2*len(core_R),log_path=OUT/'reimport.log')
    after = vcache.load(OUT/'reimport.npz')['verts'][::2]
    before = vcache.load(OUT/'v180/bake.npz')['verts']
    difference = float(np.linalg.norm(after-before,axis=-1).max()/rig.diag*100)
    assert difference < .001 and np.isfinite(after).all()
    report['reimport'] = {'first_key_seconds':first,'last_key_seconds':last,'frames':len(after),
        'max_error_pct_diag':difference,'closure_max_error_pct_diag':float(np.linalg.norm(after[-1]-after[0],axis=-1).max()/rig.diag*100),
        'bones':len(doc['skins'][0]['joints']),'materials':len(doc.get('materials',[]))}
    dump(OUT/'report.json',report)
    labels = Image.new('RGBA',(768,768),(0,0,0,0));d=ImageDraw.Draw(labels)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
    for row,view in enumerate(['Source camera','Opposite camera']):
        for col,title in enumerate(['Original excerpt / 21 frames','Complete gait cycle / 17 frames']):
            x,y=col*384,row*384;d.rectangle((x,y,x+383,y+57),fill='#19202a')
            d.text((x+10,y+6),title,fill='white',font=font);d.text((x+10,y+31),view,fill='white',font=font)
    labels.save(OUT/'labels.png')
    cmd=['ffmpeg','-v','error','-y']
    for video in videos:
        cmd+=['-stream_loop','-1','-i',str(video)]
    filters=';'.join(f'[{i}:v]scale=384:384,setsar=1[v{i}]' for i in range(4))
    filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|384_0|0_384|384_384[grid];[grid][4:v]overlay=0:0[out]'
    # Integer repeats of both clips: the comparison itself also closes cleanly.
    cmd+=['-i',str(OUT/'labels.png'),'-filter_complex',filters,'-map','[out]',
          '-frames:v',str(np.lcm(len(v),len(core_R))),'-r','12','-an','-c:v','libx264','-crf','18',str(OUT/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/'comparison.mp4'),'-vf',
        'select=eq(n\\,34)','-frames:v','1',str(OUT/'review.png')],check=True)
    print(json.dumps(report['playback']),flush=True)


if __name__=='__main__':
    main()
