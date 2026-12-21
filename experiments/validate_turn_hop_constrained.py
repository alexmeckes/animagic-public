"""Verify replay, latent preservation, anchor feedback and first-write ownership."""
from pathlib import Path
import json,hashlib,numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_turn_hop_constrained'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def export(v):
 a=v.astype(np.float32)[:,:,[2,0,1]].copy();a[:,:,0]*=-1;return a
p=json.loads((OUT/'protocol.json').read_text());r=json.loads((OUT/'run-record.json').read_text())
assert r['status']=='completed_needs_visual_review' and r['stage1_calls']==r['anchor_generations']==0
assert all(sha(ROOT/n)==h for n,h in p['frozen_inputs'].items())
assert all(sha(OUT/'checkpoint'/n)==h for n,h in p['checkpoint_hashes'].items())
assert all(sha(OUT/'replay/output'/n)==h for n,h in p['baseline_output_hashes'].items())
assert all(d['latents_unchanged'] for d in r['decodes'].values())
base=np.load(OUT/'baseline/output/deformations_vertices.npy');faces=np.load(OUT/'baseline/output/deformations_faces.npy')
anchor=np.load(OUT/'checkpoint/anchor-native.npz');checks={}
for branch in ['replay','constrained']:
 v=np.load(OUT/branch/'output/deformations_vertices.npy');f=np.load(OUT/branch/'output/deformations_faces.npy')
 assert np.isfinite(v).all() and np.array_equal(f,faces) and np.array_equal(v[0],base[0])
 assembled={0:anchor['vertices']}; windows=[]
 for row in [w for w in r['windows'] if w['branch']==branch]:
  wi=row['window'];folder=OUT/branch/'windows'
  a=np.load(folder/f'{wi:02d}-anchor.npz');raw=np.load(folder/f'{wi:02d}-raw.npz');returned=np.load(folder/f'{wi:02d}-returned.npz')
  # The frozen stride8 windows are0..15,8..23,15..30; subsampling1 gives15 targets.
  start=[0,8,15][wi];assert len(raw['vertices'])==len(returned['vertices'])==15
  assert np.array_equal(a['vertices'],assembled[start]),'Decoder did not use the saved first-write projected anchor'
  for i,y in enumerate(returned['vertices'],start+1):assembled.setdefault(i,y)
  windows.append(dict(window=wi,anchor_frame=start,anchor_matches_previously_retained_mesh=True,anchor_gate_passed=row['anchor_geometry']['passes'],anchor_edit_p95_over_height=row['anchor_edit_p95_over_height'],raw_to_returned_max_delta=float(abs(raw['vertices']-returned['vertices']).max())))
 assert np.array_equal(export(np.stack([assembled[k] for k in sorted(assembled)])),v),'Window ownership differs from first-write'
 checks[branch]=dict(frames=len(v),windows=windows,blocked=r['decodes'][branch]['blocked'])
 # Baseline first window must not change just because it is captured.
 if branch=='constrained':
  first=np.load(OUT/'replay/windows/00-raw.npz')['vertices'];assert np.array_equal(first,np.load(OUT/'constrained/windows/00-raw.npz')['vertices'])
post=np.load(OUT/'posthoc/output/deformations_vertices.npy');candidate=np.load(OUT/'constrained/output/deformations_vertices.npy');H=float(np.ptp(base[0,:,2]))
max_initial=float(abs(candidate[:16]-post[:16]).max()/H)
assert max_initial<1e-5,'Same projection in first window differs from prior posthoc fit'
report=dict(technical_status='replay_exact_frozen_inputs_intact_anchor_feedback_verified',visual_status='pending',frozen_inputs_unchanged=True,checks=checks,first16_vs_posthoc_max_coordinate_error_over_height=max_initial,stage1_calls=0,anchor_generations=0,representation='Dense mesh diagnostic; not a skeletal game export')
(OUT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
