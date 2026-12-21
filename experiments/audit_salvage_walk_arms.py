"""Recheck saved arm candidates, full-hand clearance and hash-bound review artifacts."""
from pathlib import Path
import json,hashlib,sys
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
OUT=ROOT/'experiments/out';NAMES=['salvage_walk_arm_swing','salvage_walk_arm_clearance']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 r=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');dom=r.weights.argmax(1);cf=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);env=json.loads((OUT/NAMES[-1]/'clearance-envelope.json').read_text());report={}
 for name in ['salvage_walk_head_stability']+NAMES:
  z=np.load(OUT/name/('stabilized.npz' if 'head' in name else 'candidate.npz'));v=np.einsum('tjab,njb->tna',z['R'],cf)+np.einsum('nj,tja->tna',r.weights,z['position']);rows={}
  for s,b in enumerate([15,21]):
   gap=(1 if s==0 else -1)*v[:,dom==b,0]-np.array(env['lateral_outside_bound'][s])[:,None];rows[['L','R'][s]]=dict(min_gap=float(gap.min()),violating_frames=int((gap.min(1)<0).sum()),mean_violation=float(np.maximum(-gap,0).mean()))
  report[name]=rows
 dump(OUT/NAMES[-1]/'clearance-check.json',report)
 for name in NAMES:
  folder=OUT/name;protocol=json.loads((folder/'protocol.json').read_text());assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
  videos={}
  for video in ['comparison','comparison-slow','other-view','other-view-slow']:
   cap=cv2.VideoCapture(str(folder/(video+'.mp4')));fps=cap.get(cv2.CAP_PROP_FPS);count=0
   while True:
    ok,_=cap.read()
    if not ok:break
    count+=1
   cap.release();assert count==64 and abs(fps-(6.4 if 'slow' in video else 12.8))<1e-8;videos[video]=dict(frames=count,fps=fps,all_frames_decoded=True)
  preservation=json.loads((folder/'preservation.json').read_text());assert preservation['other_rotations_max_error']==preservation['fixed_positions_max_error']==preservation['unaffected_mesh_max_error']==0
  dump(folder/'validation.json',dict(input_hashes_match=True,preservation=preservation,videos=videos,scope='Representation and media integrity only; not motion quality acceptance.'))
  evidence=[p for p in folder.iterdir() if p.is_file() and p.suffix in ['.npz','.json','.mp4','.jpg'] and p.name not in ['review-hashes.json','workflow-review.json']]
  evidence += [ROOT/'docs/reviews/salvage-walk-arm-swing.md',Path(__file__),*[ROOT/f'experiments/{prefix}{name}.py' for prefix in ['', 'render_', 'review_']]]
  hashes={str(p.relative_to(ROOT)):sha(p) for p in evidence};dump(folder/'review-hashes.json',hashes)
  dump(folder/'workflow-review.json',dict(reviewer='Codex agent',date='2026-09-12',summary=dict(technical_status='passed',status='rejected' if name==NAMES[0] else 'needs_review',export=False),record='docs/reviews/salvage-walk-arm-swing.md',hash_manifest_sha256=sha(folder/'review-hashes.json'),visual_scope='Source/before/after and orthogonal phase sheets; dense phase sequence for clearance candidate. No claim of continuous realtime playback.',reason='Visible overlap in relaxed trial; clearance follow-up improves carriage but has source, far-swing and deformation limitations.',user_acceptance='not_given'))
 print('Input hashes, unchanged regions, all video frames and review manifests verified.')
if __name__=='__main__':main()
