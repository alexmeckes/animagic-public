"""Actual-export review: source video plus source/opposite/front mesh cameras."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from experiments.exp_fresh_goat import OUT, NAME, dump
from experiments.exp_sv4d_fox import blender_camera


def main():
    summary = json.loads((OUT/'concept.json').read_text())
    candidates = summary['candidate_export']
    quality = json.loads(Path(summary['quality']['report']).read_text())
    kind = 'glb' if 'glb' in quality['artifacts'] else 'abc'
    actual = quality['artifacts'][kind]
    if not actual.get('bake'):
        raise RuntimeError('Export could not be inspected; inspect its error before rendering')
    rig = load_rig('runs/goat-fresh/rig/rig_data.npz')
    review = OUT/'review'
    review.mkdir(exist_ok=True)
    cameras = json.loads(Path('runs/goat-fresh/rig/turnaround/cameras.json').read_text())
    source = cameras['cameras']['side_high']
    cam = PinholeCamera.from_blender(source)
    center = (rig.verts_world.min(0)+rig.verts_world.max(0))/2
    cameras['cameras']['opposite'] = blender_camera(cam.orbited(center,[0,0,1],np.pi), source)
    dump(review/'cameras.json', cameras)
    for view in ['side_high','opposite','front']:
        output = review/f'{view}.mp4'
        if output.exists():
            continue
        command = [str(Settings().blender_bin), '-b', '--factory-startup', '--python',
                   'experiments/blender_review_export.py', '--', '--input', actual['path'],
                   '--cache', actual['bake'], '--cameras', str(review/'cameras.json'), '--view', view,
                   '--out', str(output), f'--floor={rig.verts_world[:,2].min()}']
        with (review/f'{view}.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        print('Rendered actual export:', view, flush=True)
    labels = Image.new('RGBA', (1024,648), (0,0,0,0))
    d = ImageDraw.Draw(labels)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 18)
    for i, text in enumerate(['Generated action video','Export: source direction','Export: opposite direction','Export: front direction']):
        x,y = (i%2)*512,(i//2)*324
        d.rectangle((x,y,x+511,y+35),fill='#19202a')
        d.text((x+12,y+7),text,fill='white',font=font)
    labels.save(review/'labels.png')
    command = ['ffmpeg','-v','error','-y']
    for path in [candidates['source_video'], review/'side_high.mp4', review/'opposite.mp4', review/'front.mp4']:
        command += ['-i',str(path)]
    filters = ';'.join(f'[{i}:v]scale=512:288,fps=24,setsar=1,pad=512:324:0:36[v{i}]' for i in range(4))
    filters += ';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    command += ['-i',str(review/'labels.png'),'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-crf','18',str(review/'comparison.mp4')]
    subprocess.run(command,check=True)
    for label, second in [('start',.3),('rear',2.2),('lower',3.8),('turn',5.2),('end',7.5)]:
        subprocess.run(['ffmpeg','-v','error','-y','-ss',str(second),'-i',str(review/'comparison.mp4'),
                        '-frames:v','1',str(review/f'{label}.jpg')],check=True)
    dump(review/'provenance.json', {'actual_export':actual['path'],'sha256':actual['sha256'],
         'quality_status':quality['status'],'camera_follows_root':False,'review_floor_only':True,
         'source_direction_reframed_to_include_whole_motion':True})
    print(review/'comparison.mp4',flush=True)


if __name__ == '__main__':
    main()
