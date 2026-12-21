"""Render the exact-track diagnostic beside native fox motion, with export checks."""
import json
from pathlib import Path
import subprocess
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic import vcache
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.stages.cleanup import motion_vertices
from animagic.stages.export import export_skeletal
from experiments.exp_sv4d_fox import data, dump
from experiments.exp_exact_tracks import OUT


def main():
    rig, _, _ = data()
    root = OUT/'review'; root.mkdir(exist_ok=True)
    columns = [('truth', None, None, 'Known animation'),
               ('default', 'two_full', 'pass2', 'Exact tracks / current solver'),
               ('data_only', 'two_full_data_only_1000', 'pass2', 'Exact tracks / no motion priors'),
               ('cleanup', 'two_full_data_only_1000', 'cleaned', 'Same solve + foot cleanup')]
    cameras = Path('experiments/out/sv4d_fox/cameras.json')
    videos = []
    checks = {}
    for view in ['v0', 'v180']:
        for label, case, stage, title in columns:
            if label == 'truth':
                videos.append(Path('experiments/out/sv4d_fox/review/truth')/view/'preview.mp4')
                continue
            folder = root/label/view
            if not (folder/'preview.mp4').exists():
                candidate = OUT/case/('cleaned_inplace.bvh' if stage == 'cleaned' else 'pass2.bvh')
                res = export_skeletal(Settings(preview_size=384), Path('runs/fox/rig/rigged.glb'),
                    candidate, folder, camera_json=cameras, camera_view=view, follow_root=False,
                    bake_npz=folder/'bake.npz', log_dir=folder/'logs')
                dump(folder/'manifest.json', res)
            motion = np.load(OUT/case/f'{stage}.npz')
            expected = motion_vertices(rig, motion['R'], motion['t'])
            baked = vcache.load(folder/'bake.npz')['verts']
            error = np.linalg.norm(baked-expected, axis=-1)
            assert np.isfinite(baked).all() and error.max()/rig.diag < 1e-5
            checks[f'{label}/{view}'] = {'frames': len(baked), 'vertices': baked.shape[1],
                'max_bake_error_pct_diag': float(error.max()/rig.diag*100)}
            videos.append(folder/'preview.mp4')
            print('Rendered and checked', label, view, flush=True)
    dump(root/'bake_checks.json', checks)
    candidate = root/'data_only/v180/animated.glb'
    reimport = root/'reimport_bake.npz'
    run_script(Settings(), 'bake_vertices', input=str(candidate), out=str(reimport),
               start=1, end=42, log_path=root/'reimport.log')
    before = vcache.load(root/'data_only/v180/bake.npz')['verts']
    # GLB keys at 1/12..21/12 seconds become Blender frames 2,4,...42 at 24 fps.
    after = vcache.load(reimport)['verts'][1::2]
    difference = np.linalg.norm(after-before, axis=-1)
    assert np.isfinite(after).all() and difference.max()/rig.diag < 1e-5
    raw = candidate.read_bytes(); length = struct.unpack_from('<I', raw, 12)[0]
    gltf = json.loads(raw[20:20+length])
    dump(root/'reimport_checks.json', {'frames': len(after), 'vertices': after.shape[1],
        'bones': len(gltf['skins'][0]['joints']), 'materials': len(gltf.get('materials',[])),
        'animations': len(gltf.get('animations',[])),
        'max_vertex_difference_pct_diag': float(difference.max()/rig.diag*100),
        'time_mapping': 'GLB 1/12..21/12 seconds; Blender 24 fps frames 2,4,...42'})
    banner = Image.new('RGBA', (1536,768), (0,0,0,0)); d = ImageDraw.Draw(banner)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 20)
    for row, view in enumerate(['Source camera', 'Opposite camera']):
        for col, (_,_,_,title) in enumerate(columns):
            x,y = col*384,row*384
            d.rectangle((x,y,x+383,y+57), fill='#19202a')
            d.text((x+10,y+6),title,fill='white',font=font)
            d.text((x+10,y+31),view,fill='white',font=font)
    banner.save(root/'labels.png')
    cmd = ['ffmpeg','-v','error','-y']
    for video in videos:
        cmd += ['-stream_loop','3','-i',str(video)]
    filters = ';'.join(f'[{i}:v]scale=384:384,setsar=1[v{i}]' for i in range(8))
    filters += ';[v0][v1][v2][v3][v4][v5][v6][v7]xstack=inputs=8:layout=0_0|384_0|768_0|1152_0|0_384|384_384|768_384|1152_384[grid];[grid][8:v]overlay=0:0[out]'
    cmd += ['-i',str(root/'labels.png'),'-filter_complex',filters,'-map','[out]',
            '-an','-c:v','libx264','-crf','18',str(root/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(root/'comparison.mp4'),
        '-vf','select=eq(n\\,7)','-frames:v','1',str(root/'frame7.png')],check=True)
    print(root/'comparison.mp4',flush=True)


if __name__ == '__main__':
    main()
