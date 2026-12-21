"""Translate masks without rescaling; preserve inverse image offsets and shared crop."""
from pathlib import Path
import json, hashlib, tarfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/out/dog_actionmesh_turn_hop'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    prior = json.loads((OUT/'input-provenance.json').read_text())
    raw = OUT/'input-uncentered'
    assert not raw.exists(), 'Preserve completed conditioning'
    (OUT/'input').rename(raw)
    (OUT/'input').mkdir()
    (OUT/'input-provenance.json').rename(OUT/'input-provenance-uncentered.json')
    arrays, records = [], []
    for i, path in enumerate(sorted(raw.glob('*.png'))):
        assert sha(path) == prior['input_hashes'][path.name]
        a = np.array(Image.open(path).convert('RGBA'))
        h, w = a.shape[:2]
        y, x = np.where(a[:,:,3] > 127)
        center = np.array([(x.min()+x.max())/2, (y.min()+y.max())/2])
        dx, dy = np.rint(np.array([(w-1)/2, (h-1)/2])-center).astype(int)
        # Pad the canvas so no alpha pixel is clipped by integer translation.
        moved = np.zeros((h*3, w*3, 4), np.uint8)
        yy, xx = np.where(a[:,:,3] > 0)
        moved[yy+h+dy, xx+w+dx] = a[yy, xx]
        assert np.array_equal(moved[yy+h+dy, xx+w+dx], a[yy, xx])
        arrays.append(moved)
        records.append(dict(frame=i, source_frame=prior['selected_indices'][i], time=prior['sample_times_seconds'][i],
            original_silhouette_center_xy=center.tolist(), input_translation_xy=[int(w+dx),int(h+dy)],
            restore_translation_xy=[int(-w-dx),int(-h-dy)], clipped_visible_pixels=0, inverse_visible_rgba_exact=True))
    boxes=[]
    # Retain every alpha pixel above faint residue (8/255), with a shared margin.
    for a in arrays:
        y,x=np.where(a[:,:,3]>8);boxes.append([x.min(),y.min(),x.max()+1,y.max()+1])
    boxes=np.array(boxes);x0,y0=np.maximum(boxes[:,:2].min(0)-20,0);x1,y1=np.minimum(boxes[:,2:].max(0)+20,arrays[0].shape[1::-1])
    crop=[int(x0),int(y0),int(x1),int(y1)]
    for i,a in enumerate(arrays):
        cropped=a[y0:y1,x0:x1];removed=a[:,:,3].copy();removed[y0:y1,x0:x1]=0
        assert removed.max()<=8 and np.count_nonzero(cropped[:,:,3]>127)==np.count_nonzero(a[:,:,3]>127)
        records[i]['discarded_alpha_max']=int(removed.max())
        Image.fromarray(cropped).save(OUT/'input'/f'{i:04}.png')
    prior.update(records=records,shared_crop_xyxy=crop,crop='Integer translation and one shared crop; no per-frame scale change; crop excludes only alpha<=8 residue.',
        inverse_pixel_map='Original source xy = cropped xy + shared crop origin - input_translation_xy',
        input_hashes={p.name:sha(p) for p in sorted((OUT/'input').glob('*.png'))})
    (OUT/'input-provenance.json').write_text(json.dumps(prior,indent=2)+'\n')
    (OUT/'image-space-trajectory.json').write_text(json.dumps(dict(records=records,shared_crop_xyxy=crop,
        limits='Pose-dependent silhouette center, not calibrated root or 3D travel. Both image-plane translations removed for recovery; offsets retained separately.'),indent=2)+'\n')
    protocol=json.loads((OUT/'protocol.json').read_text())
    protocol.update(input_hashes=prior['input_hashes'],pipeline_sha256=json.loads((ROOT/'experiments/out/dog_actionmesh_hurdle_decoder/protocol.json').read_text())['pipeline_sha256'])
    (OUT/'gpu-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    with tarfile.open(OUT/'input.tar.gz','w:gz') as t:
        t.add(OUT/'input',arcname='input');t.add(OUT/'gpu-protocol.json',arcname='protocol.json')
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    for start in range(0,31,12):
        indices=range(start,min(31,start+12));im=Image.new('RGB',(1600,330*3),'#dce3eb');d=ImageDraw.Draw(im)
        for k,i in enumerate(indices):
            a=Image.open(OUT/'input'/f'{i:04}.png');tile=Image.new('RGBA',a.size,'#dce3eb');tile.alpha_composite(a);tile.thumbnail((390,290));x=k%4*400;y=k//4*330;im.paste(tile.convert('RGB'),(x+(400-tile.width)//2,y+30));d.text((x+5,y+5),f'{i}: {prior["sample_times_seconds"][i]:.3f}s',font=font,fill='black')
        im.save(OUT/f'conditioning-{start:02}.jpg')
    print('CONDITIONED',crop,'31 frames, no opaque pixels clipped',flush=True)

if __name__=='__main__':main()
