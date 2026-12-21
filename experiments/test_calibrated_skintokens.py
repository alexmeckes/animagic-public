"""Freeze weight-only regressions, then replay the unchanged hop fitting policy."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_dog_skintokens import ROOT, OUT, BASE, load_rig, measure, skin, sha, save, regions


def main():
    assert not (OUT/'frozen-motion-regressions.json').exists(), 'Preserve completed test'
    r = load_rig(BASE/'rig_data.npz'); candidate = load_rig(OUT/'rig_data.npz')
    all_checks = {}
    for name, folder in [
        ('hop', BASE),
        ('trot', ROOT/'experiments/out/dog_actionmesh/skintokens/paw_binding/refit'),
        ('hurdle', ROOT/'experiments/out/dog_actionmesh_hurdle_landing_rig/fit')]:
        motion = np.load(folder/'motion.npz')
        original = skin(r, r.weights, motion['R'], motion['position'])
        revised = skin(r, candidate.weights, motion['R'], motion['position'])
        before, after = measure(r, original), measure(r, revised)
        checks = {}
        for region in before:
            a = np.array(before[region]['p95_log_strain']); b = np.array(after[region]['p95_log_strain'])
            checks[region] = dict(before_worst=float(a.max()), after_worst=float(b.max()),
                                  max_regression=float((b-a).max()),
                                  within_allowance=bool(np.all(b<=a*1.10+.01)))
        masks = regions(r)
        displacement = {key: float(np.percentile(np.linalg.norm(
            revised[:,mask].mean(1)-original[:,mask].mean(1),axis=-1),95)/np.ptp(r.verts_arm[:,2]))
                        for key,mask in masks.items() if key.endswith('_paw')}
        all_checks[name] = dict(before=before, after=after, regions=checks,
                               paw_center_displacement_p95_over_height=displacement,
                               motion_sha256=sha(folder/'motion.npz'),
                               all_regions_pass=all(c['within_allowance'] for c in checks.values()))
        if name=='hop':
            np.savez_compressed(OUT/'frozen-hop.npz', baseline=original, candidate=revised)
    save('frozen-motion-regressions.json', all_checks)
    print(json.dumps({n:dict(pass_regions=x['all_regions_pass'],regions=x['regions']) for n,x in all_checks.items()},indent=2))

    # Save executable adapters rather than edit any historical experiment.
    # The only solver behavior change is to freeze the previously estimated camera.
    # All numerical optimization settings, observations, bounds and budgets match.
    fit = OUT/'hop'; orient = fit/'orientation'
    fit.mkdir(exist_ok=False); orient.mkdir()
    registration=json.loads((BASE/'registration.json').read_text())
    for folder in [fit,orient]:
        for name in ['annotations.json','registration.json','orientation-evidence.json']:
            shutil.copyfile(BASE/name,folder/name)
        (folder/'rig_data.npz').symlink_to(OUT/'rig_data.npz')
        for name in ['source_frames','source.mp4','previous']:
            (folder/name).symlink_to((BASE/name).resolve())
        rest=dict(np.load(BASE/'rest.npz'));rest['weights']=candidate.weights
        np.savez_compressed(folder/'rest.npz',**rest)
    source=ROOT/'experiments/fit_turn_hop_structure.py'
    code=source.read_text()
    code=code.replace("R=Path(__file__).resolve().parents[1]", f"R=Path({str(ROOT)!r})")
    code=code.replace("P=R/'experiments/out/dog_turn_hop_structure'",f"P=Path({str(fit)!r})")
    line=next(x for x in code.splitlines() if x.startswith(' cal=least_squares('))
    cam=json.loads((BASE/'camera.json').read_text())
    params=[cam['azimuth'],cam['elevation'],float(np.log(cam['scale'])),*cam['shift']]
    code=code.replace(line, f" from types import SimpleNamespace\n cal=SimpleNamespace(x=np.array({params!r}),success=True)  # frozen baseline camera")
    code=code.replace("method='Single weak-perspective camera, fit on frame0 source landmarks only. Does not establish a calibrated physical AI camera.'", "method='Frozen baseline weak-perspective camera; no camera refit in rig calibration comparison.'")
    executable=fit/'executed-fit.py';executable.write_text(code)
    save('replay-protocol.json', dict(source_script_sha256=sha(source),executed_script_sha256=sha(executable),
         changed='Static rig weights only; same camera, annotations, orientation priors, optimization budgets and motion limits.',
         camera_sha256=sha(BASE/'camera.json'),original_first_fit_sha256=sha(BASE.parent/'motion.npz'),
         original_selected_sha256=sha(BASE/'motion.npz'),
         diagnostic_policy='Replay even if regression checks fail, to finish the controlled comparison; failures remain recorded and block promotion.'))
    for args,folder in [([],fit),(['--orientation'],orient)]:
        with (folder/'fit.log').open('w') as log:
            subprocess.run([sys.executable,str(executable),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
    for key, filename in [('export','export_turn_hop_structure.py'),('render','render_turn_hop_structure.py')]:
        code=(ROOT/'experiments'/filename).read_text()
        code=code.replace("R=Path(__file__).resolve().parents[1]",f"R=Path({str(ROOT)!r})")
        code=code.replace("P=R/'experiments/out/dog_turn_hop_structure'",f"P=Path({str(fit)!r})")
        code=code.replace('original_skin_weights_unchanged=True','original_skin_weights_unchanged=False')
        (orient/f'executed-{key}.py').write_text(code)
    print('Replay complete; Blender export/render adapters saved.',flush=True)


if __name__=='__main__': main()
