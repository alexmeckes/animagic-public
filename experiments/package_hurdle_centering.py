"""Show source, immutable failed recovery and centered recovery without smoothing."""
from pathlib import Path
import json
import subprocess
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/out/dog_actionmesh_hurdle_endframe'
OUT = ROOT / 'experiments/out/dog_actionmesh_hurdle_centered'

def main():
    provenance = json.loads((OUT / 'input-provenance.json').read_text())
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 23)
    small = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 17)
    cap = cv2.VideoCapture(str(BASE / 'source.mp4'))
    selected = set(provenance['selected_indices'])
    source = []
    for i in range(provenance['source_frame_count']):
        ok, bgr = cap.read()
        assert ok
        if i in selected:
            source.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    assert len(source) == 31
    for view, suffix in [('x', ''), ('minus_x', '-opposite')]:
        folder = OUT / ('comparison-frames' + suffix)
        folder.mkdir(exist_ok=True)
        for i in range(31):
            image = Image.new('RGB', (1600, 680), '#eaf0f7')
            draw = ImageDraw.Draw(image)
            for x, label in [(16, 'SAME AI SOURCE'), (620, 'BEFORE: original conditioning'), (1120, 'AFTER: centered conditioning')]:
                draw.text((x, 16), label, font=font, fill='#192d41')
            panels = [(source[i], 0, 600), (Image.open(BASE / f'render-{view}' / f'{i:04}.png'), 600, 500),
                      (Image.open(OUT / f'render-{view}' / f'{i:04}.png'), 1100, 500)]
            for panel, x, width in panels:
                panel = ImageOps.contain(panel, (width, 530))
                image.paste(panel, (x + (width - panel.width) // 2, 65 + (530 - panel.height) // 2))
            draw.text((16, 612), f'{i/6:.3f}s | Raw recovered surfaces, not the original rig | Native 6 fps; no smoothing or invented poses', font=small, fill='#192d41')
            draw.text((16, 643), 'Centered trial removes screen travel; trajectory saved separately. Cameras fixed per run; framing differs between runs.', font=small, fill='#192d41')
            image.save(folder / f'{i:04}.png')
        video = OUT / f'comparison{suffix}.mp4'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', '6', '-i', str(folder / '%04d.png'),
                        '-vf', 'fps=24', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)], check=True)
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(video), '-filter_complex',
                        'fps=6,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse', '-loop', '0',
                        str(OUT / f'comparison{suffix}.gif')], check=True)

if __name__ == '__main__':
    main()
