"""Hash-bound report for a partial repair; preserve failed skin and motion gates."""
from pathlib import Path
import json,hashlib,struct,io
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_jump';OUT=BASE/'articulated_paws';FIT=OUT/'fit'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for stage in [OUT/'protocol.json',FIT/'protocol.json']:
 d=json.loads(stage.read_text());assert all(sha(ROOT/p)==h for p,h in d['hashes'].items())
a=np.load(BASE/'skeletal/rig_data.npz');b=np.load(OUT/'rig_data.npz');assert all(np.array_equal(a[k],b[k]) for k in a.files if k!='weights');assert np.count_nonzero(b['weights'],axis=1).max()<=4
m0=np.load(BASE/'skeletal/fit/motion.npz');m=np.load(FIT/'motion.npz');names=json.loads(str(b['bone_names']));selected=[names.index('bone_'+str(j)) for j in [9,10,11,13,14,15]];other=[j for j in range(31) if j not in selected];assert np.array_equal(m0['root'],m['root']) and np.array_equal(m0['angles'][:,other],m['angles'][:,other]);bounds=[]
for js,lo,hi in [([9,13],[-90,-30,-30],[50,30,30]),([10,14],[-110,-15,-15],[20,15,15]),([11,15],[-70,-15,-15],[70,15,15])]:
 for j in js:
  angles=np.rad2deg(m['angles'][:,names.index('bone_'+str(j))]);assert (angles>=np.array(lo)-1e-7).all() and (angles<=np.array(hi)+1e-7).all();bounds.append(dict(bone=j,min=angles.min(0).tolist(),max=angles.max(0).tolist(),limit_min=lo,limit_max=hi))
def glb(p):
 z=p.read_bytes();n=struct.unpack_from('<I',z,12)[0];return json.loads(z[20:20+n]),z[28+n:]
def pix(j,z):
 b=j['bufferViews'][j['images'][0]['bufferView']];s=b.get('byteOffset',0);return np.array(Image.open(io.BytesIO(z[s:s+b['byteLength']])).convert('RGBA'))
j,z=glb(FIT/'dog-skintokens-jump.glb');o,q=glb(BASE/'original-dog.glb');assert np.array_equal(pix(j,z),pix(o,q));assert len(j['skins'])==1 and len(j['skins'][0]['joints'])==31 and not any(p.get('targets') for mesh in j['meshes'] for p in mesh['primitives'])
rt=json.loads((FIT/'roundtrip.json').read_text());pre=json.loads((FIT/'preview24/preview-review.json').read_text());assert rt['passed'] and pre['all_subframes_finite'] and pre['native_export_max_error']<1e-4;assert rt['glb_sha256']==sha(FIT/'dog-skintokens-jump.glb')==pre['glb_sha256']
files=[OUT/'protocol.json',OUT/'metrics.json',OUT/'rig_data.npz',OUT/'probe-render-review.json',OUT/'probes.npz',FIT/'protocol.json',FIT/'motion.npz',FIT/'evaluated.npz',FIT/'metrics.json',FIT/'comparison-metrics.json',FIT/'region-detail.json',FIT/'roundtrip.json',FIT/'preview24/preview-review.json',FIT/'dog-skintokens-jump.glb',FIT/'dog-skintokens-jump.blend',FIT/'comparison.gif',FIT/'comparison.mp4',BASE/'firm_paws/metrics.json']
review=dict(date='2026-09-16',summary=dict(status='partial_improvement_rejected_as_complete_repair',technical_status='failed',export='diagnostic_skin_export_parity_passed'),reviewer='Codex',visual=dict(coverage='All31 native frames in both front three-quarter views; packaged frames32/48 at24fps; four independent +/-90degree wrist probe pairs',observed=['Distal paw block no longer changes shape substantially','Crouch toe curl reduced, still unlike flat source paws','Flight wrist transition still compressed/bulged','Root, hind-leg joint motion and missing jump height unchanged']),decision='Retain as separate review candidate; do not replace baseline, promote defaults, or call paw repair complete. Independent collar probe failure and active wrist-transition strain remain.',checks=dict(skeleton_geometry_exact=True,rest_mesh_exact=True,texture_pixels_exact=True,max_influences=4,root_and_other_joint_angles_exact=True,hard_angle_bounds=bounds,blender_roundtrip=rt),failures={'first_full_rigid_skin':'Collar probe strain worsened substantially; preserved in firm_paws','pivot_aligned_skin':'Paw rigidity/trajectory improve but collar probe gate still slightly fails','bounded_fit':'Improved orientation and center error; right full-paw strain and both wrist-transition strain regress; whole surface gate still fails'},limits=['No GPU or new animation generation','73 independent poses evaluated, four visually reviewed; no broad skin qualification','No contact, triangle-intersection, loop or game-engine acceptance','Dense paw orientation remains an imperfect target; matching it does not establish source fidelity'],hashes={str(p.relative_to(BASE)):sha(p) for p in files},user_acceptance=None)
(FIT/'workflow-review.json').write_text(json.dumps(review,indent=2)+'\n');print(json.dumps(review['summary']))
