"""Bounded shared-crop ablation for the missed pre-jump crouch."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/out/dog_actionmesh_hurdle_centered'
OUT = ROOT / 'experiments/out/dog_actionmesh_hurdle_foreground'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name, value): (OUT / name).write_text(json.dumps(value, indent=2) + '\n')

def main():
    OUT.mkdir(exist_ok=False)
    (OUT / 'input').mkdir()
    (OUT / 'output').mkdir()
    paths = sorted((BASE / 'input').glob('*.png'))
    arrays = [np.array(Image.open(p)) for p in paths]
    boxes = []
    for a in arrays:
        y, x = np.where(a[:, :, 3] > 127)
        boxes.append([x.min(), y.min(), x.max()+1, y.max()+1])
    boxes = np.array(boxes)
    lo = np.maximum(boxes[:, :2].min(0) - 20, 0)
    hi = np.minimum(boxes[:, 2:].max(0) + 20, arrays[0].shape[1::-1])
    x0, y0 = map(int, lo); x1, y1 = map(int, hi)
    records = []
    for i, (p, a) in enumerate(zip(paths, arrays)):
        cropped = a[y0:y1, x0:x1].copy()
        removed = a[:, :, 3].copy(); removed[y0:y1, x0:x1] = 0
        # A data assertion, not a tunable threshold: fail if this crop cuts anything
        # more opaque than the faint residue observed in this particular case.
        assert removed.max() <= 8, (i, int(removed.max()))
        assert np.count_nonzero(cropped[:, :, 3] > 127) == np.count_nonzero(a[:, :, 3] > 127)
        assert np.array_equal(cropped, a[y0:y1, x0:x1])
        Image.fromarray(cropped).save(OUT / 'input' / p.name)
        records.append(dict(frame=i, removed_nonzero_alpha_pixels=int(np.count_nonzero(removed)),
                            removed_alpha_max=int(removed.max()), preserved_crop_rgba_exact=True,
                            high_confidence_foreground_lost=0))
    for name in ['source.mp4', 'source-review.json', 'source-coverage.json', 'image-space-trajectory.json']:
        shutil.copy2(BASE / name, OUT / name)
    prior = json.loads((BASE / 'input-provenance.json').read_text())
    save('baseline-input-provenance.json', prior)
    prior.update(baseline=str(BASE.relative_to(ROOT)),
                 crop='Single sequence-wide crop around union of alpha>127, plus20px. No per-frame scale/translation change.',
                 shared_crop_xyxy=[x0, y0, x1, y1], crop_audit=records,
                 inverse_pixel_map='Original source xy = cropped xy + shared_crop_xy - per-frame input_translation_xy in image-space-trajectory.json',
                 input_hashes={p.name: sha(p) for p in sorted((OUT / 'input').glob('*.png'))})
    save('input-provenance.json', prior)
    save('protocol.json', dict(status='prepared_needs_review',
        hypothesis='Discarding faint exterior mask residue improves crop occupancy and recovery of the source folded-leg crouch.',
        failing_layer='Raw ActionMesh articulated pose; no original-mesh transfer or SkinTokens fitting.',
        baseline=str(BASE.relative_to(ROOT)), user_feedback='thats still not quite right, the pose pre jump isnt quite there yet either',
        changed='One shared crop; exterior discarded alpha at most8/255. No hard threshold inside crop.',
        frozen=dict(source=True, source_timing=True, centering=True, seed=44, stage0_steps=100, stage1_steps=30, frames=31, fps=6),
        budget='One completed inference, no seed or guidance sweep.',
        primary_review=dict(frames=[7,8,9,10,11], seconds=[7/6,11/6], channels=['front-leg fold versus reach','chest compression relative to paws','hind-leg compression']),
        regressions=dict(frames=list(range(31)), channels=['body shape','head and tail','takeoff and landing','near/far paws']),
        acceptance='Visible crouch agreement must improve. Numeric strain or a better anchor alone cannot pass this repair.',
        limits=['Fixed single-view recovery; hidden joints are inferred.','Existing XY centering still removes global vertical and horizontal travel.','Different effective crop can change first-pose mesh and topology.','No claim that improved resolution guarantees better pose.'],
        hashes={str(p.relative_to(ROOT)): sha(p) for p in [BASE/'source.mp4', BASE/'output/deformations_vertices.npy', BASE/'output/deformations_faces.npy', BASE/'input-provenance.json']}))
    with tarfile.open(OUT / 'input.tar.gz', 'w:gz') as t: t.add(OUT / 'input', arcname='input')
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 18)
    for chunk in range(3):
        ids = list(range(chunk*11, min(31,(chunk+1)*11)))
        sheet = Image.new('RGB',(1440,340*((len(ids)+2)//3)),'#dce3eb');draw=ImageDraw.Draw(sheet)
        for j,i in enumerate(ids):
            a=Image.open(OUT/'input'/f'{i:04}.png');tile=Image.new('RGBA',a.size,'#dce3eb');tile.alpha_composite(a);tile.thumbnail((470,295))
            x=j%3*480;y=j//3*340;sheet.paste(tile.convert('RGB'),(x,y+35));draw.text((x+5,y+7),f'{i:02} | {i/6:.3f}s | shared crop',fill='black',font=font)
        sheet.save(OUT/f'conditioning-review-{chunk}.jpg',quality=94)
    print(json.dumps(dict(crop=[x0,y0,x1,y1],max_removed_alpha=max(r['removed_alpha_max'] for r in records),frames=len(records))))

if __name__ == '__main__': main()
