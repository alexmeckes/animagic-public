"""One translation-only conditioning ablation; never overwrite the failed run."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/out/dog_actionmesh_hurdle_endframe'
OUT = ROOT / 'experiments/out/dog_actionmesh_hurdle_centered'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')

def main():
    OUT.mkdir(exist_ok=False)
    (OUT / 'input').mkdir()
    (OUT / 'output').mkdir()
    provenance = json.loads((BASE / 'input-provenance.json').read_text())
    records = []
    for path in sorted((BASE / 'input').glob('*.png')):
        assert sha(path) == provenance['input_hashes'][path.name]
        pixels = np.array(Image.open(path).convert('RGBA'))
        height, width = pixels.shape[:2]
        y, x = np.where(pixels[:, :, 3] > 127)
        center = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])
        shift = np.rint(np.array([(width - 1) / 2, (height - 1) / 2]) - center).astype(int)
        dx, dy = map(int, shift)
        # Translate every nontransparent pixel with integer indexing: no interpolation.
        yy, xx = np.where(pixels[:, :, 3] > 0)
        assert (xx + dx).min() >= 0 and (xx + dx).max() < width
        assert (yy + dy).min() >= 0 and (yy + dy).max() < height
        moved = np.zeros_like(pixels)
        moved[yy + dy, xx + dx] = pixels[yy, xx]
        assert np.array_equal(moved[yy + dy, xx + dx], pixels[yy, xx])
        assert np.count_nonzero(moved[:, :, 3]) == len(xx)
        Image.fromarray(moved).save(OUT / 'input' / path.name)
        i = int(path.stem)
        records.append(dict(frame=i, source_frame=provenance['selected_indices'][i],
                            time=provenance['sample_times_seconds'][i],
                            original_silhouette_center_xy=center.tolist(),
                            input_translation_xy=[dx, dy], restore_translation_xy=[-dx, -dy],
                            visible_pixels_preserved=len(xx), clipped_visible_pixels=0,
                            inverse_visible_rgba_exact=True))
    assert len(records) == 31
    for name in ['source.mp4', 'source-review.json', 'source-coverage.json']:
        shutil.copy2(BASE / name, OUT / name)
    save('baseline-provenance.json', provenance)
    provenance.update(crop='Integer translation only; alpha>127 silhouette bbox center to fixed canvas center. No rescaling.',
                      baseline=str(BASE.relative_to(ROOT)),
                      input_hashes={p.name: sha(p) for p in sorted((OUT / 'input').glob('*.png'))},
                      records=records)
    save('input-provenance.json', provenance)
    save('image-space-trajectory.json', dict(records=records,
         convention='Original silhouette center in source pixel coordinates; y down. Restore offset is inverse preprocessing translation.',
         limits='Pose-dependent bbox proxy, not anatomical root or calibrated 3D travel. Both horizontal and vertical travel removed.'))
    save('protocol.json', dict(status='prepared_needs_conditioning_review',
         hypothesis='Removing screen translation before ActionMesh reduces catastrophic body deformation.',
         baseline=str(BASE.relative_to(ROOT)), source_sha256=sha(OUT / 'source.mp4'),
         changed='Translation-only input centering; default shared crop consequently frames the dog more tightly.',
         frozen=dict(source=True, mask_pixels=True, native_frames=31, fps=6, seed=44, stage0_steps=100, stage1_steps=30),
         budget='One completed GPU inference. No source regeneration, seed sweep, skin edits or automatic acceptance.',
         limitations=['Silhouette center includes articulation; saved path is only a 2D proxy.',
                     'Default shared crop changes effective model-image scale; centering and crop occupancy are not separately isolated.',
                     'New anchor generation can change mesh topology; compare deformation relative to each own first pose.',
                     'Source settling limitation and hidden paws remain; temporal-window failure is a competing hypothesis.'],
         stopping_rule='Review every raw pose from both sides; reject gross shape failure before transfer/rig fitting.'))
    with tarfile.open(OUT / 'input.tar.gz', 'w:gz') as archive:
        archive.add(OUT / 'input', arcname='input')
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 18)
    for chunk in range(3):
        indices = list(range(chunk * 11, min(31, (chunk + 1) * 11)))
        sheet = Image.new('RGB', (1500, 320 * ((len(indices) + 2) // 3)), '#dce3eb')
        draw = ImageDraw.Draw(sheet)
        for j, i in enumerate(indices):
            image = Image.open(OUT / 'input' / f'{i:04}.png')
            # Fixed display crop across sequence for readable conditioning review.
            crop = image.crop((400, 220, 1380, 940))
            tile = Image.new('RGBA', crop.size, '#dce3eb')
            tile.alpha_composite(crop)
            tile.thumbnail((490, 280))
            x, y = j % 3 * 500, j // 3 * 320
            sheet.paste(tile.convert('RGB'), (x, y + 30))
            draw.text((x + 5, y + 5), f'{i:02d} | {i/6:.3f}s | centered input', font=font, fill='black')
        sheet.save(OUT / f'conditioning-review-{chunk}.jpg', quality=94)
    print(json.dumps(dict(case=str(OUT), frames=len(records), clipped=0, exact_visible_pixel_roundtrip=True)))

if __name__ == '__main__':
    main()
