"""Inspect the skeletal pilot, select a loop only if it passes, render actual exports."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import paw_groups
from animagic.stages.export import export_skeletal
from animagic.stages.fit import build_bvh
from animagic.stages.motion_quality import check_export, sha256
from animagic.stages.playback import find_locomotion_loop
from experiments.exp_sv4d_fox import blender_camera
from experiments.salvage_run_pilot import OUT, CHAR, dump


def main():
    cdir = next((CHAR/'concepts').glob('*'))
    man = json.loads((cdir/'manifest.json').read_text())
    fit = man['stages']['ik']['outputs']
    skel = man['stages']['skeletal']['outputs']
    s = Settings(preview=False)
    rig = load_rig(CHAR/'rig/rig_data.npz')
    quality = check_export(s, CHAR/'rig/rig_data.npz', {'glb': skel['out']}, OUT/'raw_quality',
        frames=fit['frames'], fps=fit['fps'], playback='loop', expected=skel['bake_npz'],
        baseline=fit['before_cleanup_bvh'])
    motion = bvh.load(fit['bvh'])
    P, R = bvh.forward_kinematics(motion)
    indices = [motion.index(n) for n in rig.bone_names]
    if None in indices:
        raise ValueError('Recovered BVH lost rig bones')
    R, t = R[:, indices], P[:, indices]-rig.heads
    verts = motion_vertices(rig, R, t)
    selection = find_locomotion_loop(verts, motion.fps, rig.diag,
        [g['vert_idx'] for g in paw_groups(rig)], front=(0,-1,0))
    dump(OUT/'loop_selection.json', selection)
    actual = quality['artifacts']['glb']
    chosen = {'kind': 'full diagnostic take', 'glb': skel['out'], 'quality': quality['report']}
    if selection['passed']:
        start, end = selection['start'], selection['end_exclusive']
        cr, ct = R[start:end], t[start:end]
        closed_r, closed_t = np.concatenate([cr,cr[:1]]), np.concatenate([ct,ct[:1]])
        dest = OUT/'loop'; dest.mkdir(exist_ok=True)
        bvh.write(build_bvh(rig,closed_r,closed_t,motion.fps),dest/'run.bvh')
        exported = export_skeletal(s, CHAR/'rig/rigged.glb', dest/'run.bvh', dest,
            preview=False, loop=True, bake_npz=dest/'bake.npz', log_dir=dest)
        loop_quality = check_export(s, CHAR/'rig/rig_data.npz', {'glb':exported['out']}, dest/'quality',
            frames=len(closed_r), fps=motion.fps, playback='loop', expected=dest/'bake.npz', first_frame=0)
        chosen = {'kind':'selected cycle; rig qualification still needs_review',
                  'glb':exported['out'],'quality':loop_quality['report']}
        dump(OUT/'loop_result.json', chosen)
    # Full-take comparisons preserve time alignment with the generated source.
    review = OUT/'review'; review.mkdir(exist_ok=True)
    cameras = json.loads((CHAR/'rig/turnaround/cameras.json').read_text())
    source = cameras['cameras']['side_high']
    cam = PinholeCamera.from_blender(source)
    center = (rig.verts_world.min(0)+rig.verts_world.max(0))/2
    cameras['cameras']['opposite'] = blender_camera(cam.orbited(center,[0,0,1],np.pi),source)
    dump(review/'cameras.json', cameras)
    for view in ['side_high','opposite','front']:
        output = review/f'{view}.mp4'
        if output.exists():
            continue
        cmd = [str(s.blender_bin),'-b','--factory-startup','--python','experiments/blender_review_export.py',
            '--','--input',actual['path'],'--cache',actual['bake'],'--cameras',str(review/'cameras.json'),
            '--view',view,'--out',str(output),f'--floor={rig.verts_world[:,2].min()}']
        with (review/f'{view}.log').open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('Rendered',view,flush=True)
    labels = Image.new('RGBA',(1024,648),(0,0,0,0)); draw = ImageDraw.Draw(labels)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    for i,label in enumerate(['Generated run reference','Recovered rig: source view','Recovered rig: opposite view','Recovered rig: front view']):
        x,y = i%2*512,i//2*324
        draw.rectangle((x,y,x+511,y+35),fill='#19202a'); draw.text((x+12,y+7),label,fill='white',font=font)
    labels.save(review/'labels.png')
    cmd = ['ffmpeg','-v','error','-y']
    for path in [OUT/'reference.mp4',review/'side_high.mp4',review/'opposite.mp4',review/'front.mp4']:
        cmd += ['-i',str(path)]
    filters = ';'.join(f'[{i}:v]scale=512:288,fps=24,setsar=1,pad=512:324:0:36[v{i}]' for i in range(4))
    filters += ';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    cmd += ['-i',str(review/'labels.png'),'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-crf','18',str(review/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'comparison.mp4'),'-vf',
        'fps=1,scale=512:324,tile=2x4','-frames:v','1',str(review/'contact_sheet.png')],check=True)
    dump(OUT/'review_result.json', {'status':'needs_review','new_videos':1,'source_rig_preserved':True,
        'chosen_candidate':chosen,'full_take_quality':quality['report'], 'loop_selection':selection,
        'review_video':str(review/'comparison.mp4'),'review_glb_sha256':sha256(actual['path'])})
    print('Review saved',review/'comparison.mp4',flush=True)


if __name__ == '__main__':
    main()
