"""Review native fox motion and reconstruction variants from source and opposite cameras."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.stages.export import export_skeletal

OUT = Path('experiments/out/sv4d_fox')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--labels', nargs='+')
    args = p.parse_args()
    labels = ['truth', 'single', 'true180', 'generated4']
    root = OUT/'review'; root.mkdir(exist_ok=True)
    manifest = json.loads((root/'manifest.json').read_text()) if (root/'manifest.json').exists() else {}
    for view in ['v0', 'v180']:
        for label in labels:
            if args.labels and label not in args.labels:
                continue
            folder = root/label/view; folder.mkdir(parents=True, exist_ok=True)
            if (folder/'preview.mp4').exists():
                continue
            if label == 'truth':
                result = run_script(Settings(), 'render_gt_animation', input='runs/fox/source.glb', action='Walk',
                    cameras=str(OUT/'cameras.json'), view=view, out_dir=str(folder), seconds=41/24, fps=24,
                    texture='none', log_path=folder/'render.log')
                subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(folder/'gt_video.mp4'),
                    '-vf', 'select=not(mod(n\\,2)),setpts=N/(12*TB),scale=384:384', '-frames:v', '21',
                    '-r', '12', '-c:v', 'libx264', '-crf', '16', str(folder/'preview.mp4')], check=True)
            else:
                result = export_skeletal(Settings(preview_size=384), Path('runs/fox/rig/rigged.glb'),
                    OUT/'solve'/label/'inplace.bvh', folder, camera_json=OUT/'cameras.json', camera_view=view,
                    follow_root=False, bake_npz=folder/'bake.npz', log_dir=folder/'logs')
            manifest[f'{label}/{view}'] = result
            (root/'manifest.json').write_text(json.dumps(manifest, indent=2))
            print('Rendered', label, view, flush=True)
    if args.labels:
        return
    banner = Image.new('RGBA', (1536, 768), (0, 0, 0, 0)); d = ImageDraw.Draw(banner)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 20)
    titles = ['Known animation', 'Single-view solve', '+ Real opposite view', '+ Four SV4D views']
    for row, view in enumerate(['Source camera', 'Opposite camera']):
        for col, title in enumerate(titles):
            x, y = col*384, row*384
            d.rectangle((x, y, x+383, y+57), fill='#19202a')
            d.text((x+10, y+6), title, fill='white', font=font)
            d.text((x+10, y+31), view, fill='white', font=font)
    banner.save(root/'labels.png')
    cmd = ['ffmpeg', '-v', 'error', '-y']
    for view in ['v0', 'v180']:
        for label in labels:
            cmd += ['-stream_loop', '3', '-i', str(root/label/view/'preview.mp4')]
    filters = ';'.join(f'[{i}:v]scale=384:384,setsar=1[v{i}]' for i in range(8))
    filters += ';[v0][v1][v2][v3][v4][v5][v6][v7]xstack=inputs=8:layout=0_0|384_0|768_0|1152_0|0_384|384_384|768_384|1152_384[grid];[grid][8:v]overlay=0:0[out]'
    cmd += ['-i', str(root/'labels.png'), '-filter_complex', filters,
        '-map', '[out]', '-an', '-c:v', 'libx264', '-crf', '18', str(root/'comparison.mp4')]
    subprocess.run(cmd, check=True)
    print(root/'comparison.mp4', flush=True)


if __name__ == '__main__':
    main()
