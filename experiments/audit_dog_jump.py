"""Audit new jump while preserving prior character/binding and source limitations."""
from pathlib import Path
import json,hashlib,struct,io
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_jump';OLD=ROOT/'experiments/out/dog_actionmesh';FIT=BASE/'skeletal/fit'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def glb(p):
 b=p.read_bytes();n=struct.unpack_from('<I',b,12)[0];return json.loads(b[20:20+n]),b[28+n:]
def pixels(j,b):
 z=j['bufferViews'][j['images'][0]['bufferView']];a=z.get('byteOffset',0);return np.array(Image.open(io.BytesIO(b[a:a+z['byteLength']])).convert('RGBA'))
protocol=json.loads((BASE/'protocol.json').read_text());inputs=json.loads((BASE/'input-provenance.json').read_text());run=json.loads((BASE/'run-record.json').read_text());rt=json.loads((FIT/'roundtrip.json').read_text());preview=json.loads((BASE/'preview24/preview-review.json').read_text());stop=json.loads((BASE/'gpu-stop.json').read_text());metrics=json.loads((FIT/'metrics.json').read_text());dense=json.loads((BASE/'dense/metrics.json').read_text());visual=json.loads((BASE/'final-visual-review.json').read_text())
assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
for stage in [BASE/'dense/protocol.json',FIT/'protocol.json']:
 q=json.loads(stage.read_text());assert all(sha(ROOT/p)==h for p,h in q['hashes'].items())
recovery=json.loads((BASE/'output-recovery.json').read_text());assert recovery['status']=='recovered_completed_mesh_frames' and recovery['model_reruns']==0
assert all(sha(BASE/'output'/p)==h for p,h in recovery['hashes'].items())
assert inputs['input_hashes']==run['input_hashes']
assert all(sha(BASE/'input'/p)==h for p,h in inputs['input_hashes'].items())
assert sha(BASE/'skeletal/rig_data.npz')==sha(OLD/'skintokens/paw_binding/rig_data.npz')
j,b=glb(FIT/'dog-skintokens-jump.glb');a,c=glb(OLD/'original-dog.glb');texture_same=np.array_equal(pixels(j,b),pixels(a,c));assert texture_same and rt['passed'] and preview['native_export_max_error']<1e-4 and stop['status']=='EXITED'
end=max(j['accessors'][s['input']]['max'][0] for animation in j['animations'] for s in animation['samplers']);assert abs(end-5)<1e-5
rig=np.load(BASE/'skeletal/rig_data.npz');names=json.loads(str(rig['bone_names']));weights=rig['weights'];trunk=weights[:,[names.index(n) for n in ['bone_0','bone_1','bone_2']]].sum(1)>.7;regions=np.load(OLD/'skintokens/paw_binding/regions.npz');geo=np.load(FIT/'evaluated.npz');H=float(np.ptp(rig['verts_world'][:,2]));phase={}
for label,v in [('dense',geo['target']),('skeletal',geo['vertices'])]:
 torso=v[:,trunk].mean(1);pawmin=np.array([v[:,regions[n],2].min(1) for n in ['front_left','front_right','hind_left','hind_right']]);phase[label]=dict(torso_z=torso[:,2].tolist(),body_apex_rise_over_height=float((torso[12:14,2].mean()-torso[0,2])/H),apex_lowest_paw_relative_opening_over_height=float((pawmin[:,12:14].min()-pawmin[:,0].min())/H),final_torso_motion_range_over_height=float(np.linalg.norm(np.ptp(torso[21:],axis=0))/H),interpretation='Source-derived phase indices; vertical direction fixed from original mesh. Opening sole level is only an inferred reference, not calibrated ground or a contact test.')
(BASE/'phase-metrics.json').write_text(json.dumps(phase,indent=2)+'\n')
files=['protocol.json','source.mp4','video-provenance.json','source-review.json','input-provenance.json','run-record.json','output-recovery.json','gpu-stop.json','landmarks.json','raw-motion-review.json','final-visual-review.json','phase-metrics.json','comparison.gif','comparison.mp4','dense/candidate.npz','dense/metrics.json','skeletal/rig_data.npz','skeletal/fit/motion.npz','skeletal/fit/metrics.json','skeletal/fit/dog-skintokens-jump.glb','skeletal/fit/dog-skintokens-jump.blend','skeletal/fit/roundtrip.json','preview24/preview-review.json']
review=dict(date='2026-09-16',summary=dict(technical_status=metrics['technical_status'],status=visual['decision'],export='diagnostic_skeletal_GLB_native_parity_passed'),services=['One Kling3 pro jump video','Local cached BRIA masking','One ActionMesh A100 inference, cached model','Local dense transfer and joint fit on unchanged corrected SkinTokens dog rig; no new rigging'],inference_serialization_failure_preserved=run['status']=='failed',completed_frames_recovered_without_resampling=True,rig_binding_exact_to_endorsed_trot=True,texture_pixels_exact=texture_same,export_seconds=end,dense_metrics=dense,fit_metrics=metrics,phase=phase,visual=visual,gpu_final=stop['status'],limits=['Source clips head/tail briefly at apex; single-view inferred surfaces','31 recovered poses at6fps; 24fps preview is interpolation','New action tests fixed binding; its own motion was fitted, so this is not held-out pose-fitting accuracy','Contact, loop, engine and generalization qualification remain separate'],hashes={p:sha(BASE/p) for p in files},user_acceptance=None)
(BASE/'workflow-review.json').write_text(json.dumps(review,indent=2)+'\n');print(json.dumps(dict(summary=review['summary'],phase=phase),indent=2))
