"""Preserve causal weight-only test, refit tradeoffs and actual skeletal delivery."""
from pathlib import Path
import json,hashlib,struct,io
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh/skintokens';OUT=BASE/'paw_binding';FIT=OUT/'refit'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def glb(p):
 b=p.read_bytes();n=struct.unpack_from('<I',b,12)[0];return json.loads(b[20:20+n]),b[28+n:]
def texture(j,b):
 z=j['bufferViews'][j['images'][0]['bufferView']];a=z.get('byteOffset',0);return np.array(Image.open(io.BytesIO(b[a:a+z['byteLength']])).convert('RGBA'))
old=dict(np.load(BASE/'rig_data.npz'));new=dict(np.load(OUT/'rig_data.npz'))
assert all(np.array_equal(old[k],new[k]) for k in old if k!='weights')
for path in [OUT/'protocol.json',FIT/'protocol.json']:
 protocol=json.loads(path.read_text());assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
assert sha(OUT/'motion.npz')==sha(BASE/'fit/motion.npz')
v0=np.load(BASE/'fit/evaluated.npz')['vertices'];v1=np.load(FIT/'evaluated.npz')['vertices'];x=old['verts_world'];regions=np.load(OUT/'regions.npz');faces=old['faces'];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(x[edges[:,0]]-x[edges[:,1]],axis=-1);edges=edges[length>1e-7];length=length[length>1e-7];regional={}
for name,ids in regions.items():
 mask=np.zeros(len(x),bool);mask[ids]=True;take=mask[edges].all(1);values=[]
 for v in [v0,v1]:
  ratio=np.linalg.norm(v[:,edges[take,0]]-v[:,edges[take,1]],axis=-1)/length[take];values.append(float(np.percentile(abs(np.log(np.maximum(ratio,1e-8))),95)))
 regional[name]=dict(before=values[0],after=values[1],reduction=1-values[1]/values[0])
metrics=json.loads((FIT/'metrics.json').read_text());weightonly=json.loads((OUT/'metrics.json').read_text());rt=json.loads((FIT/'roundtrip.json').read_text());render=json.loads((FIT/'render-review.json').read_text());j,b=glb(FIT/'dog-skintokens-trot.glb');a,c=glb(BASE/'raw_transfer.glb');tex=np.array_equal(texture(j,b),texture(a,c));assert tex and rt['passed'] and render['blender_skin_vs_fit_max_error']<1e-5
visual=json.loads((FIT/'visual-review.json').read_text())
files=[OUT/n for n in ['protocol.json','metrics.json','rig_data.npz','motion.npz','probes.npz','regions.npz','probe-review.jpg','probe-render-review.json']]+[FIT/n for n in ['protocol.json','metrics.json','motion.npz','evaluated.npz','roundtrip.json','render-review.json','visual-review.json','dog-skintokens-trot.blend','dog-skintokens-trot.glb','comparison.gif','comparison.mp4']]
report=dict(date='2026-09-16',summary=dict(technical_status=metrics['technical_status'],status='retained_targeted_paw_repair_whole_fidelity_still_failed',export='diagnostic_skeletal_GLB_native_Blender_parity_passed'),causal_weight_test=weightonly,refit=metrics,regional_refit_strain=regional,visual=visual,checks=dict(skeleton_and_rest_exact=True,weight_only_motion_exact=True,original_texture_pixels_exact=tex,native_roundtrip=rt),services='Local numerical skin correction, local same-budget refit and Blender renders only. No GPU or generation calls.',limits=['Static quadruped branch inference relies on known axes and four low terminal limbs','This fixes demonstrated cross-limb weight contamination; source fidelity, contacts and generalization not qualified','Original 3% surface/paw gates still fail, and slight RMS/trajectory regressions are retained','No independent game-engine playback or continuous-time animation acceptance'],hashes={str(p.relative_to(ROOT)):sha(p) for p in files},script_hashes={n:sha(ROOT/'experiments'/n) for n in ['repair_dog_skintokens_paw_binding.py','refit_dog_skintokens_paws.py','render_dog_skintokens_paw_refit.py','validate_dog_skintokens_paw_refit.py','render_dog_paw_binding_probes.py','package_dog_paw_repair.py',Path(__file__).name]},user_acceptance=None)
(FIT/'workflow-review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(summary=report['summary'],paw_strain=regional['front_right'],export_error=rt['max_vertex_error']),indent=2))
