"""Transfer only the control-supported elbow-box correction to the frozen hop."""
from pathlib import Path
import shutil,subprocess,sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dog_crouch_control import ROOT,OUT,CAL,BASE,read,save,sha,write_fitter

P=OUT/'hop_elbow_bounds'
assert not P.exists(),'Preserve completed hop trial'
P.mkdir();(P/'orientation').mkdir()
for folder in [P,P/'orientation']:
    for name in ['annotations.json','orientation-evidence.json','rest.npz','registration.json']:
        shutil.copyfile(BASE/name,folder/name)
    (folder/'rig_data.npz').symlink_to(CAL/'rig_data.npz')
    (folder/'source_frames').symlink_to((BASE/'source_frames').resolve())
write_fitter(P,True)
file=P/'executed-fit.py';code=file.read_text().replace('Exact synthetic oracle evidence; not image detection or AI video',
    'Existing agent-annotated AI-hop observations; no new landmarks supplied')
file.write_text(code)
save(P/'protocol.json',dict(
    hypothesis='Allowing inward front-elbow flexion should improve the real hop fit on the same calibrated SkinTokens rig.',
    changed='Only front elbow X bounds from[-10,140] to[-110,20] degrees. Existing camera, observations, weights, objectives, budgets and initialization policy fixed.',
    evidence='Known-pose crouch lies outside old front-elbow range; corrected range improves recovery without changing the skeleton.',
    budget='One120+320 first fit then320 orientation correction; no new observations or GPU.',
    gates=dict(source_p95_regression_pixels_max=2.,each_region_strain_allowance='baseline*1.1+.01'),
    hashes={str(p.relative_to(ROOT)):sha(p) for p in [file,Path(__file__),CAL/'rig_data.npz',BASE/'motion.npz',BASE/'evaluated.npz',BASE/'annotations.json',BASE/'orientation-evidence.json',OUT/'metrics.json']}))
for args,folder in [([],P),(['--orientation'],P/'orientation')]:
    with (folder/'fit.log').open('w') as log:
        subprocess.run([sys.executable,str(file),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
for label,name in [('export','export_turn_hop_structure.py'),('render','render_turn_hop_structure.py')]:
    code=(ROOT/'experiments'/name).read_text()
    code=code.replace('R=Path(__file__).resolve().parents[1]',f'R=Path({str(ROOT)!r})')
    code=code.replace("P=R/'experiments/out/dog_turn_hop_structure'",f'P=Path({str(P)!r})')
    code=code.replace('original_skin_weights_unchanged=True','original_skin_weights_unchanged=True')
    (P/'orientation'/f'executed-{label}.py').write_text(code)
print('Completed elbow-bound-only AI-hop replay.')
