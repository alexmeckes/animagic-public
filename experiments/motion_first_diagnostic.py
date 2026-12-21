"""Shared transfer controls. Mannequin fall remains target-conditioned inference."""
from pathlib import Path
from types import SimpleNamespace
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.reference_motion import retarget
from animagic.stages.contact_cleanup import fk
from animagic.stages.fit import build_bvh
from animagic.measurements import digest
from animagic import bvh
OUT=ROOT/'experiments/out/motion_first_diagnostic';RIG=ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz'
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')

def main():
 r=load_rig(RIG);refpath=ROOT/'experiments/out/salvage_run_control/reference/source_motion.npz';ref=dict(np.load(refpath))
 mapping=json.loads((ROOT/'profiles/salvage-direct-soldier-run.json').read_text());bones=dict(mapping['bones'])
 for a,b,sa,sb in mapping['segments']:bones[a]=sa;bones[b]=sb
 assert set(bones)==set(r.bone_names)
 si={n:i for i,n in enumerate(ref['names'])};left=ref['heads'][si[mapping['left_hips'][0]]]-ref['heads'][si[mapping['left_hips'][1]]];left[2]=0;left/=np.linalg.norm(left)
 Q=np.stack([left,np.cross([0,0,1],left),[0,0,1]],1).T
 heads=np.array([ref['heads'][si[bones[n]]]@Q.T for n in r.bone_names])*.5
 tails=np.array([ref['tails'][si[bones[n]]]@Q.T for n in r.bone_names])*.5
 human=SimpleNamespace(heads=heads,tails=tails,parents=r.parents,bone_names=r.bone_names,n_bones=r.n_bones)
 np.savez(OUT/'mannequin.npz',heads=heads,tails=tails,parents=r.parents,names=r.bone_names)
 simple={n:n for n in r.bone_names};segments=[[a,b,a,b] for a,b,sa,sb in mapping['segments']]
 provenance={};cases={}
 # No new neural run: these are the exact cached rejected/retained predictions.
 old=json.loads((ROOT/'experiments/out/salvage_contact_recovery/final-result.json').read_text());man=json.loads((Path(old['dir'])/'manifest.json').read_text())
 sources={'decoded_fall':Path(old['root_relative_diagnostics']).parent/'motion.npz',
          'recovered_fall':Path(man['stages']['recover']['outputs']['motion'])}
 for name in ['known_run','decoded_fall','recovered_fall']:
  if name=='known_run':
   src=ref;mp=bones;seg=mapping['segments'];hips=mapping['left_hips'];path=refpath
  else:
   path=sources[name];z=np.load(path);src=dict(R=z['R'],P=z['position'],heads=r.heads,names=np.array(r.bone_names),fps=z['fps'])
   mp=simple;seg=segments;hips=['L_Thigh','R_Thigh']
  local,root,first=retarget(human,src,mp,seg,hips);G,t=fk(human,local,root);P=t+heads
  intermediate=dict(R=G,P=P,heads=heads,names=np.array(r.bone_names),fps=src['fps'])
  local2,root2,second=retarget(r,intermediate,simple,segments,['L_Thigh','R_Thigh']);R,t2=fk(r,local2,root2);P2=t2+r.heads
  folder=OUT/name;folder.mkdir(exist_ok=False)
  np.savez(folder/'human.npz',R=G,position=P,fps=src['fps'])
  np.savez(folder/'target.npz',R=R,position=P2,fps=src['fps'])
  bvh.write(build_bvh(r,R,t2,float(src['fps'])),folder/'motion.bvh')
  # No floor cleanup: quantify the transfer's effects, preserving root-relative limitation.
  exactrot=float(np.rad2deg(Rotation.from_matrix((R@src['R'].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude()).max()) if name!='known_run' else None
  cases[name]=dict(source_to_human=first,human_to_target=second,frames=len(G),fps=float(src['fps']),
    fall_roundtrip_rotation_max_deg=exactrot,
    root_span_human=np.ptp(P[:,0],axis=0).tolist(),root_span_target=np.ptp(P2[:,0],axis=0).tolist())
  for d in [first,second]:assert max(d['segment_direction_max_error_deg'].values())<.01
  provenance[str(path)]=digest(path)
 for p in [RIG,ROOT/'profiles/salvage-direct-soldier-run.json',Path(__file__),ROOT/'animagic/reference_motion.py']:provenance[str(p)]=digest(p)
 save(OUT/'protocol.json',dict(direction='docs/motion-first-direction.md',path='novel-motion video reconstruction, with a separate known-run transfer control',
  budget='Three fixed input motions, one shared transfer, no optimization or new inference. Rigid mannequin plus unchanged current SkinTokens mesh.',
  hypotheses=['Is the bad opening visible without target skin?','Does known motion retain coordination through the same target transfer?'],
  assumptions=['Human proportions are inherited from saved Soldier rest anatomy at0.5scale, with22mapped target-semantic joints. Proxy is rigid primitives, no learned skin.',
   'Fall starts from target-conditioned predictions. This is not independent human inference or proof of generalization.',
   'Run control has known3D authored motion; no trusted matched3Dfall exists here.',
   'Shared transfer preserves segment directions and bone lengths; root origin is centered and scaled. Contacts and body clearance are not adapted.'],inputs=provenance))
 save(OUT/'transfer-metrics.json',cases);print(json.dumps(cases,indent=2))

if __name__=='__main__':main()
