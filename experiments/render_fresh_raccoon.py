"""Compare the real generated video with the recovered raccoon from two cameras."""
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.stages.export import export_skeletal
from animagic.workspace import Workspace


def main():
    settings = Settings(preview_size=512)
    char = Workspace(settings).char_dir('raccoon_fresh')
    summaries = sorted((char/'concepts').glob('*/summary.json'))
    if len(summaries) != 1:
        raise RuntimeError('Expected exactly one fresh raccoon concept')
    summary = json.loads(summaries[0].read_text())
    concept = summaries[0].parent
    manifest = json.loads((concept/'manifest.json').read_text())
    out = Path('experiments/out/fresh_raccoon/review')
    out.mkdir(parents=True, exist_ok=True)
    ik = manifest['stages']['ik']['outputs']
    cameras = json.loads((char/'rig/turnaround/cameras.json').read_text())
    # Leave room for the animated head turn, which extends beyond the neutral-pose framing.
    cameras['cameras']['front']['lens_mm'] *= 0.8
    cameras['cameras']['front']['shift_x'] *= 0.8
    cameras['cameras']['front']['shift_y'] *= 0.8
    review_cameras = out/'review_cameras.json'
    review_cameras.write_text(json.dumps(cameras, indent=2))
    front = export_skeletal(settings, char/'rig/rigged.glb', Path(ik['bvh']), out/'front',
                            camera_json=review_cameras, camera_view='front',
                            follow_root=True, bake_npz=out/'front/bake.npz', log_dir=out/'front/logs')
    (out/'front_export.json').write_text(json.dumps(front, indent=2))
    side = manifest['stages']['skeletal']['outputs']['preview']
    source = summary['export']['source_video']
    banner = Image.new('RGB', (1536, 36), '#19202a')
    draw = ImageDraw.Draw(banner)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 19)
    for i, label in enumerate(['Generated motion video', 'Recovered mesh: source view', 'Recovered mesh: front view']):
        draw.text((i*512+12, 7), label, fill='white', font=font)
    banner.save(out/'labels.png')
    cmd = ['ffmpeg', '-v', 'error', '-y']
    for path in [source, side, front['preview'], str(out/'labels.png')]:
        cmd += ['-i', str(path)]
    cmd += ['-filter_complex',
            '[0:v]scale=512:288,fps=24,setsar=1[a];'
            '[1:v]scale=512:288,fps=24,setsar=1[b];'
            '[2:v]scale=512:288,fps=24,setsar=1[c];'
            '[a][b][c]hstack=inputs=3:shortest=1,pad=1536:324:0:36[grid];'
            '[grid][3:v]overlay=0:0[out]',
            '-map', '[out]', '-an', '-c:v', 'libx264', '-crf', '18', str(out/'comparison.mp4')]
    subprocess.run(cmd, check=True)
    print(out/'comparison.mp4', flush=True)


if __name__ == '__main__':
    main()
