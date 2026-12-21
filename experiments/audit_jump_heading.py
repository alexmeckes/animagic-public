"""Known rotated-articulation control: joint and full skin equivariance."""
from pathlib import Path
import json,sys,importlib.util
import numpy as np
from scipy.spatial.transform import Rotation
from salvage_jump_motion import Jump,DEFAULT,ROOT
OUT=ROOT/'experiments/out/salvage_jump_heading_fix'
def audit(cls):
 m=cls();r=m.rig;coeff=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);rows=[]
 def skin(z):return np.einsum('tjab,njb->tna',z['R'],coeff)+np.einsum('nj,tja->tna',r.weights,z['position'])
 for kind,params in [('authored',DEFAULT),('fitted',np.load(OUT/'default.npz')['parameters'])]:
  p=params.copy();p[:4]=0;times=[0,20,24,34,44,51,90];base=m.generate(p,times);vertices=skin(base)
  for angle in [-45,90,180]:
   q=p.copy();q[0]=angle;Y=Rotation.from_euler('z',angle,degrees=True).as_matrix();test=m.generate(q,times)
   error=np.linalg.norm(skin(test)-vertices@Y.T,axis=-1)
   rows.append(dict(parameters=kind,heading=angle,joint_error=float(abs(test['position']-base['position']@Y.T).max()),vertex_mean=float(error.mean()),vertex_max=float(error.max())))
 return rows
if __name__=='__main__':
 spec=importlib.util.spec_from_file_location('old_jump',OUT/'baseline_solver.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 before=audit(old.Jump);after=audit(Jump);assert max(x['vertex_max']for x in after)<1e-8
 p=np.load(OUT/'default.npz')['parameters'];candidate=Jump().generate(p);baseline=np.load(OUT/'default.npz');assert abs(candidate['position']-baseline['position']).max()<1e-8
 unaffected=[j for j in range(22)if j not in [1,2,5,6]];assert np.array_equal(candidate['R'][:,unaffected],baseline['R'][:,unaffected])
 np.savez_compressed(OUT/'candidate.npz',**candidate)
 (OUT/'heading-control.json').write_text(json.dumps(dict(before=before,after=after,fixed_jump_joint_error=float(abs(candidate['position']-baseline['position']).max()),unchanged_rotations_outside_legs=True,scope='Known rigid-heading transform on two parameter sets and seven phases. No source refit or independent animation quality approval.'),indent=2)+'\n')
 print('Maximum rotated-skin error',max(x['vertex_max']for x in before),'->',max(x['vertex_max']for x in after),flush=True)
