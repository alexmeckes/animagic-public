"""Hash-bound delivery record; never infer user or engine acceptance."""
from pathlib import Path
import json,hashlib,struct,io
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_bow_ground';FIT=BASE/'skeletal/fit'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def glb(p):
 b=p.read_bytes();n=struct.unpack_from('<I',b,12)[0];return json.loads(b[20:20+n]),b[28+n:]
def pixels(j,b):
 z=j['bufferViews'][j['images'][0]['bufferView']];a=z.get('byteOffset',0);return np.array(Image.open(io.BytesIO(b[a:a+z['byteLength']])).convert('RGBA'))
def main():
 proto=json.loads((BASE/'protocol.json').read_text());assert all(sha(ROOT/p)==h for p,h in proto['hashes'].items())
 for stage in ['dense/protocol.json','skeletal/fit/protocol.json']:
  d=json.loads((BASE/stage).read_text());assert all(sha(ROOT/p)==h for p,h in d['hashes'].items())
 inp=json.loads((BASE/'input-provenance.json').read_text());run=json.loads((BASE/'run-record.json').read_text());assert run['status']=='completed_needs_visual_review';assert inp['input_hashes']==run['input_hashes'];assert all(sha(BASE/'input'/p)==h for p,h in inp['input_hashes'].items())
 stop=json.loads((BASE/'gpu-stop.json').read_text());assert stop['status']=='EXITED'
 assert sha(BASE/'skeletal/rig_data.npz')==sha(ROOT/'experiments/out/dog_actionmesh/skintokens/paw_binding/rig_data.npz')
 path=FIT/'dog-skintokens-bow_ground.glb';j,b=glb(path);a,c=glb(BASE/'original-dog.glb');same=np.array_equal(pixels(j,b),pixels(a,c));assert same
 rt=json.loads((FIT/'roundtrip.json').read_text());pre=json.loads((BASE/'preview24/preview-review.json').read_text());assert rt['passed'] and pre['native_export_max_error']<1e-4
 metrics=json.loads((FIT/'metrics.json').read_text());region=json.loads((FIT/'paw-region-audit.json').read_text());visual=json.loads((BASE/'final-visual-review.json').read_text())
 v=np.load(FIT/'evaluated.npz');H=float(np.ptp(np.load(BASE/'skeletal/rig_data.npz')['verts_world'][:,2]));ending={}
 for key in ['target','vertices']:
  ending[key]=dict(first_last_vertex_distance_p95_over_height=float(np.percentile(np.linalg.norm(v[key][-1]-v[key][0],axis=1)/H,95)),final_second_vertex_range_p95_over_height=float(np.percentile(np.linalg.norm(np.ptp(v[key][24:],axis=0),axis=1)/H,95)))
 files=['protocol.json','source-review.json','source.mp4','run-record.json','runtime-retry-protocol.json','storage-recovery.json','gpu-stop.json','landmarks.json','raw-motion-review.json','final-visual-review.json','comparison.mp4','comparison.gif','dense/metrics.json','skeletal/fit/metrics.json','skeletal/fit/paw-region-audit.json','skeletal/fit/roundtrip.json','skeletal/fit/dog-skintokens-bow_ground.glb','preview24/preview-review.json']
 review=dict(summary=dict(status=visual['decision'],technical_status=metrics['technical_status'],export='diagnostic_only_native_parity_passed'),services=dict(video_generations=2,rejected_sources=1,actionmesh_successful_inferences=1,runtime_failures_before_inference=1,new_skintokens_runs=0,rig='Same original 31-bone SkinTokens skeleton and trot-corrected skin'),visual=visual,fit=metrics,paw_regions=region,ending=ending,texture_pixels_exact=same,gpu_final_status=stop['status'],typesafe='Prospective past-experiment selection; no repair/acceptance authority. Its value must be evaluated against observed issues, not confidence alone.',limits=['Single-view inferred surface is not 3D truth','Inherited fore/aft-range gate is a diagnostic for this nonperiodic bow, not a gait acceptance rule','No engine, physical contact or loop qualification','Animated GIF repeats a one-shot; loop closure not claimed'],user_acceptance=None,hashes={p:sha(BASE/p) for p in files})
 (BASE/'workflow-review.json').write_text(json.dumps(review,indent=2)+'\n');print(json.dumps({'summary':review['summary'],'ending':ending,'gpu':stop['status']},indent=2))
if __name__=='__main__':main()
