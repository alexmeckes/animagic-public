"""Freeze the skeletal fit delivery and distinguish fidelity from export validity."""
from pathlib import Path
import json,hashlib,struct,io
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh';OUT=BASE/'skintokens';FIT=OUT/'fit'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def glb(p):
 b=p.read_bytes();n=struct.unpack_from('<I',b,12)[0];return json.loads(b[20:20+n]),b[28+n:]
def pixels(j,b):
 view=j['bufferViews'][j['images'][0]['bufferView']];a=view.get('byteOffset',0);return np.array(Image.open(io.BytesIO(b[a:a+view['byteLength']])).convert('RGBA'))
protocol=json.loads((FIT/'protocol.json').read_text());metrics=json.loads((FIT/'metrics.json').read_text());render=json.loads((FIT/'render-review.json').read_text());rt=json.loads((FIT/'roundtrip.json').read_text());visual=json.loads((FIT/'visual-review.json').read_text());result=json.loads((OUT/'result.json').read_text());stop=json.loads((OUT/'gpu-stop.json').read_text());j,b=glb(FIT/'dog-skintokens-trot.glb');oj,ob=glb(BASE/'original-dog.glb')
assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
texture_exact=np.array_equal(pixels(j,b),pixels(oj,ob))
assert rt['passed'] and render['blender_skin_vs_fit_max_error']<1e-5 and stop['status']=='EXITED' and result['prediction_count']==1 and texture_exact
files=[OUT/'protocol.json',OUT/'environment.json',OUT/'result.json',OUT/'prediction_raw.npz',OUT/'raw_transfer.glb',OUT/'rig_data.npz',OUT/'gpu-stop.json']+[FIT/n for n in ['protocol.json','motion.npz','evaluated.npz','metrics.json','render-review.json','roundtrip.json','visual-review.json','dog-skintokens-trot.glb','dog-skintokens-trot.blend','comparison.gif','bone-overlay.gif']]
report=dict(date='2026-09-16',summary=dict(technical_status=metrics['technical_status'],status=visual['decision'],export='diagnostic_skeletal_GLB_Blender_parity_passed'),actual_services=['One unconditioned SkinTokens GPU prediction: skeleton and weights, no loaded conditioning skeleton','Local CPU fit to frozen ActionMesh dense dog motion; no new video or ActionMesh inference'],binding='Original SkinTokens raw_transfer skeleton and weights retained. No manually authored/Blender-heat skeleton, weight correction, bone scale or morph residual used.',original_texture_pixels_exact=texture_exact,metrics=metrics,visual=visual,export_check=rt,gpu_status=stop['status'],hashes={str(p.relative_to(ROOT)):sha(p) for p in files},user_acceptance=None,limitations=['This action is fitted; not independent held-out motion qualification','Native Blender playback checked, target engine and subframes not qualified','Source recovery and contact errors are inherited, not solved by skeletal conversion'])
(FIT/'workflow-review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['summary'],indent=2))
