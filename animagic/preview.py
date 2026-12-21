"""Fixed-camera previews of actual exported animation, with artifact hashes."""
import json
from pathlib import Path
from .blender_runner import run_script
from .stages.motion_quality import sha256


def preview(settings, asset, cache, cameras, out, *, fixed_cameras=None, views=('front','side_high','back'), floor=0., first_frame=1):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    inputs={str(Path(p).resolve()):sha256(p) for p in [asset,cache,cameras]}
    result={}
    for view in views:
        fixed=Path(fixed_cameras)/f'{view}.camera.json' if fixed_cameras else None
        if fixed: inputs[str(fixed.resolve())]=sha256(fixed)
        result[view]=run_script(settings,'review_animation',input=str(asset),cache=str(cache),cameras=str(cameras),
            view=view,out=str(out/f'{view}.mp4'),floor=floor,first_frame=first_frame,
            fixed_camera=str(fixed) if fixed else None,log_path=out/f'{view}.log')
        print('Rendered',view,flush=True)
    for p,h in inputs.items():
        if sha256(p)!=h: raise RuntimeError('Preview mutated a source asset: '+p)
    report={'inputs':inputs,'views':result,'artifacts':{str(p):sha256(p) for p in out.glob('*.mp4')},
            'scope':'Actual exported animation with fixed cameras; generation of previews does not imply visual acceptance.'}
    (out/'preview.json').write_text(json.dumps(report,indent=2)+'\n');return report
