"""Verify unclipped alpha; package pixels only, retaining geometry locally."""
from pathlib import Path
import json
import hashlib
import shutil
import tarfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = Path(__file__).resolve().parents[1]
P = R/'experiments/out/dog_camera_angle'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    pr = json.loads((P/'protocol.json').read_text())
    assert sha(P/'truth.npz')==pr['truth_sha256']
    hashes, bounds = {}, {}
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20)
    for name in pr['cases']:
        paths = sorted((P/name/'input').glob('*.png'))
        assert len(paths)==31
        hashes[name] = {p.name:sha(p) for p in paths}
        bounds[name] = []
        for p in paths:
            a = np.asarray(Image.open(p).convert('RGBA'))
            y,x = np.where(a[:,:,3]>0)
            assert len(x)>0 and x.min()>10 and y.min()>10 and x.max()<a.shape[1]-11 and y.max()<a.shape[0]-11
            bounds[name].append([int(x.min()),int(y.min()),int(x.max()),int(y.max())])
        for start in [0,16]:
            sheet=Image.new('RGB',(1440,1160),'#d1dbe5');d=ImageDraw.Draw(sheet)
            for k,i in enumerate(range(start,min(start+16,31))):
                a=Image.open(paths[i]);bg=Image.new('RGBA',a.size,'#d1dbe5');bg.alpha_composite(a);bg.thumbnail((350,250))
                x,y=k%4*360,k//4*290
                sheet.paste(bg.convert('RGB'),(x+(360-bg.width)//2,y+32))
                d.text((x+10,y+4),f'{name}: frame{i} / {i/6:.2f}s',font=font,fill='#14283b')
            sheet.save(P/f'inputs-{name}-{start:02}.jpg',quality=95)
    assert hashes['side']['0000.png']!=hashes['quarter']['0000.png']
    worker=R/'experiments/run_dog_camera_angle_gpu.py'
    shutil.copy2(worker,P/'worker.py')
    gpu=dict(cases=pr['cases'],frames=31,fps=6,seed=44,pipeline_sha256=pr['pipeline_sha256'],worker_sha256=sha(worker),input_hashes=hashes)
    (P/'gpu-protocol.json').write_text(json.dumps(gpu,indent=2)+'\n')
    (P/'input-provenance.json').write_text(json.dumps(dict(input_hashes=hashes,alpha_bounds=bounds,all_alpha_unclipped=True,per_frame_shift=False,per_frame_scale=False),indent=2)+'\n')
    pr['frozen_inputs'].update({str(p.relative_to(R)):sha(p) for p in [P/'truth.npz',P/'cameras.json',P/'input-provenance.json',P/'gpu-protocol.json',worker]})
    for n in pr['cases']:
        pr['frozen_inputs'].update({str(p.relative_to(R)):sha(p) for p in (P/n/'input').glob('*.png')})
    (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
    with tarfile.open(P/'input.tar.gz','w:gz') as tar:
        for name in pr['cases']:
            tar.add(P/name/'input',arcname=name+'/input')
        tar.add(P/'gpu-protocol.json',arcname='protocol.json')
        tar.add(P/'worker.py',arcname='worker.py')
    print('62 unclipped rendered inputs; GPU bundle has no geometry, rig or camera truth.')


if __name__=='__main__':
    main()
