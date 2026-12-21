"""Border clipping audit, separate from late-hold shape stability."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from review_h3_fall import foreground, load, OUT, CASES, ROOT

result = {}
sheet = Image.new('RGB', (960, 660), 'white')
draw = ImageDraw.Draw(sheet)
for row, case in enumerate(CASES):
    fps, frames = load(case)
    margins = []
    for im in frames:
        mask = foreground(im)
        y, x = np.where(mask)
        h, w = mask.shape
        margins.append(int(min(x.min(), w-1-x.max(), y.min(), h-1-y.max())))
    worst = int(np.argmin(margins))
    result[case] = dict(fps=fps, border_margin_pixels=2,
        touching_frames=[i for i, m in enumerate(margins) if m<=2],
        exact_border_frames=[i for i, m in enumerate(margins) if m==0],
        minimum_clearance_px=min(margins), worst_frame=worst,
        limitation='Saturated foreground touching the border suggests clipping; review actual frames. Background and low-saturation details excluded.')
    for col, k in enumerate([0, worst, len(frames)-1]):
        im = Image.fromarray(frames[k])
        im.thumbnail((320, 180))
        sheet.paste(im, (col*320, row*220+22))
        draw.text((col*320+5, row*220+5), f'{case} frame{k} margin {margins[k]}px', fill='black')
(OUT/'border-coverage.json').write_text(json.dumps(result, indent=2)+'\n')
sheet.save(OUT/'border-coverage.jpg')
paths = [Path(__file__), ROOT/'experiments/review_h3_fall.py', OUT/'border-coverage.json', OUT/'border-coverage.jpg', OUT/'all-three.mp4']
(OUT/'aggregate-review-hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2)+'\n')
print(json.dumps({case:dict(near_border=len(r['touching_frames']), exact_border=len(r['exact_border_frames'])) for case,r in result.items()}, indent=2))
