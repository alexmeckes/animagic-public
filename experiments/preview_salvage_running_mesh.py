"""Show the frozen running skeleton on the existing repaired character mesh.

Diagnostic assembly only: no motion fitting, skin repair, floor lift or loop.
"""
import json
import argparse
from pathlib import Path
import shutil
import struct
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from animagic import bvh
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export, sha256
from experiments.preserve_salvage_mesh import preserve, read
from experiments.render_salvage_authored import render

BASE = Path('experiments/out/salvage_run_pilot')
MOTION = BASE/'skeleton_running_contacts'
SKIN = BASE/'conditioned_run_final'
OUT = BASE/'running_mesh_preview'


def restore_unlit_material(neutral, animated):
    """Restore the known Blender roundtrip changes to the unlit cuff material."""
    src, _ = read(neutral); dst, binary = read(animated)
    assert src.get('textures') == dst.get('textures')
    assert len(src['materials']) == len(dst['materials'])
    for a, b in zip(src['materials'], dst['materials']):
        if a == b: continue
        assert a['name'] == b['name'] == 'CuffInterior'
        assert {k:v for k,v in a.items() if k!='pbrMetallicRoughness'} == {k:v for k,v in b.items() if k!='pbrMetallicRoughness'}
        x, y = a['pbrMetallicRoughness'], b['pbrMetallicRoughness']
        assert x.keys() == y.keys() == {'baseColorFactor', 'metallicFactor', 'roughnessFactor'}
        assert np.allclose(x['baseColorFactor'], y['baseColorFactor'], atol=1e-8, rtol=0)
        assert x['metallicFactor'] == y['metallicFactor'] == 0
        assert x['roughnessFactor'] == 1 and y['roughnessFactor'] == .9
    dst['materials'] = src['materials']
    raw = json.dumps(dst, separators=(',', ':')).encode(); raw += b' '*((-len(raw))%4)
    animated.write_bytes(struct.pack('<III', 0x46546c67, 2, 28+len(raw)+len(binary))+
                         struct.pack('<II', len(raw), 0x4e4f534a)+raw+
                         struct.pack('<II', len(binary), 0x004e4942)+binary)


def make_sheet(review):
    import cv2
    sheet = Image.new('RGB', (1024, 1260), '#19202a')
    for row, view in enumerate(['front', 'side_high', 'opposite']):
        capture = cv2.VideoCapture(str(review/f'{view}.mp4'))
        for col, source_frame in enumerate([114, 119, 124, 129, 134, 139]):
            capture.set(cv2.CAP_PROP_POS_FRAMES, source_frame-84)
            ok, frame = capture.read(); assert ok
            tile = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((341, 192))
            x, y = col%3*341, (col//3+row*2)*210
            sheet.paste(tile, (x, y+18))
            ImageDraw.Draw(sheet).text((x+8, y), f'{view} / source {source_frame}', fill='white')
        capture.release()
    sheet.save(review/'mesh_sheet.png')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    review = OUT/'review'; review.mkdir(exist_ok=True)
    source_rig = load_rig('runs/salvage-pear/rig/rig_data.npz')
    skin_rig = load_rig(SKIN/'rig_data.npz')
    assert source_rig.bone_names == skin_rig.bone_names
    assert np.array_equal(source_rig.parents, skin_rig.parents)
    assert np.max(abs(source_rig.heads-skin_rig.heads)) < 1e-6
    assert np.max(abs(source_rig.arm_world-skin_rig.arm_world)) < 1e-8
    inputs = [MOTION/'motion.npz', MOTION/'motion.bvh', SKIN/'rigged.glb', SKIN/'rig_data.npz']
    hashes = {str(p): sha256(p) for p in inputs}
    # Reuse exactly the checked BVH rather than rebuild or alter its timing.
    shutil.copy2(MOTION/'motion.bvh', OUT/'run.bvh')
    shutil.copy2(SKIN/'rigged.glb', OUT/'rigged.glb')
    shutil.copy2(SKIN/'rig_data.npz', OUT/'rig_data.npz')
    take = bvh.load(OUT/'run.bvh')
    result = export_skeletal(Settings(), OUT/'rigged.glb', OUT/'run.bvh', OUT,
                             preview=False, bake_npz=OUT/'bake.npz', log_dir=OUT)
    assert result['mapped_bones'] == result['total_bones'] == len(source_rig.bone_names)
    restore_unlit_material(OUT/'rigged.glb', OUT/'animated.glb')
    preserve(OUT/'rigged.glb', OUT/'animated.glb')
    quality = check_export(Settings(), OUT/'rig_data.npz', {'glb': str(OUT/'animated.glb')},
                           OUT/'quality', frames=take.n_frames, fps=take.fps,
                           playback=None, expected=OUT/'bake.npz', first_frame=1)
    print('Export/reimport:', quality['artifacts']['glb'].get('failed_checks'), flush=True)
    for view in ['front', 'side_high', 'opposite']:
        render(OUT/'animated.glb', OUT/'quality/glb_reimport.npz', view,
               review/f'{view}.mp4', ['--first-frame', '1'])
        print('Rendered', view, flush=True)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 18)
    labels = Image.new('RGBA', (1024, 324), (0, 0, 0, 0)); draw = ImageDraw.Draw(labels)
    for i, title in enumerate(['Deckhand / front', 'Deckhand / side']):
        draw.rectangle((i*512, 0, (i+1)*512, 35), fill='#19202a')
        draw.text((i*512+12, 8), title, font=font, fill='white')
    labels.save(review/'labels.png')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(review/'front.mp4'),
                    '-i', str(review/'side_high.mp4'), '-i', str(review/'labels.png'),
                    '-filter_complex', '[0:v]pad=512:324:0:36[a];[1:v]pad=512:324:0:36[b];'
                    '[a][b]hstack=shortest=1[c];[c][2:v]overlay=0:0[out]',
                    '-map', '[out]', '-an', '-c:v', 'libx264', '-crf', '18',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(review/'mesh_review.mp4')], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(review/'mesh_review.mp4'),
                    '-vf', 'setpts=2*PTS', '-r', '24', '-an', '-c:v', 'libx264', '-crf', '18',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(review/'mesh_review_half_speed.mp4')], check=True)
    # Diagnostic sample indices cover support, flight and deeper flexion.
    make_sheet(review)
    assert hashes == {str(p): sha256(p) for p in inputs}
    report = dict(status='needs_visual_and_deformation_review', input_hashes=hashes,
                  export=result, technical_quality=quality['report'],
                  failed_checks=quality['artifacts']['glb'].get('failed_checks'),
                  contract='Exact frozen skeleton on existing repaired skin. 84 frames at 24 FPS; '
                           'in-place diagnostic take, no new fitting or closed-loop claim.',
                  artifacts={str(p): sha256(p) for p in [OUT/'animated.glb', OUT/'run.bvh',
                             review/'mesh_review.mp4', review/'mesh_review_half_speed.mp4', review/'opposite.mp4']},
                  limitations=['Source motion remains unapproved.', 'Existing skin was tuned for an earlier motion.',
                               'No target-engine or subframe qualification.', 'No new skin or rig repairs.'])
    (OUT/'preview_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(review/'mesh_review.mp4', flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--motion',type=Path,default=MOTION)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args();MOTION=args.motion;OUT=args.out
    main()
