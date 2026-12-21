"""Periodic interpolation of the frozen contact fit; no contact optimization rerun."""
from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
P=R/'experiments/out/spider_walk_v2/game-walk';D=P/'smooth';(D/'fit').mkdir(parents=True,exist_ok=False);a=np.load(P/'fit/motion.npz');r=load_rig(P/'skintokens/calibrated/reimported-rig.npz');oldfps=int(a['fps']);duration=(len(a['angles'])-1)/oldfps;fps=60;times=np.arange(round(duration*fps)+1)/fps;q=CubicSpline(np.arange(len(a['angles']))/oldfps,a['angles'],axis=0,bc_type='periodic')(times);local=Rotation.from_euler('xyz',q.reshape(-1,3)).as_matrix().reshape(len(q),r.n_bones,3,3);rot=np.empty_like(local);pos=np.zeros((len(q),r.n_bones,3))
for j,p in enumerate(r.parents):
 if p<0:rot[:,j]=local[:,j];pos[:,j]=r.heads[j]
 else:rot[:,j]=rot[:,p]@local[:,j];pos[:,j]=pos[:,p]+np.einsum('fij,j->fi',rot[:,p],r.heads[j]-r.heads[p])
v=np.zeros((len(q),len(r.verts_arm),3))
for j in range(r.n_bones):v+=r.weights[:,j][None,:,None]*(np.einsum('fij,vj->fvi',rot[:,j],r.verts_arm-r.heads[j])+pos[:,j,None])
assert np.max(abs(q[::2]-a['angles']))<1e-12
np.savez_compressed(D/'fit/motion.npz',R=rot,position=pos,angles=q,root=np.zeros((len(q),3)),frames=np.arange(len(q)),fps=fps);np.savez_compressed(D/'fit/evaluated.npz',vertices=v,faces=r.faces,frames=np.arange(len(q)),fps=fps)
(D/'skintokens/calibrated').mkdir(parents=True);(D/'godot_check').mkdir()
for n in ['reimported-rig.npz','rigged-spider.glb']:shutil.copy2(P/'skintokens/calibrated'/n,D/'skintokens/calibrated'/n)
for n in ['sample.gd','project.godot']:shutil.copy2(P/'godot_check'/n,D/'godot_check'/n)
shutil.copy2(P/'contact-targets.npz',D/'contact-targets.npz');shutil.copy2(P/'protocol.json',D/'source-protocol.json')
(D/'interpolation.json').write_text(json.dumps(dict(method='Periodic cubic interpolation of local Euler curves sampled at60fps; all original30fps keys retained exactly. Actual export remains linear sampled skeletal curves.',reason='Linear30fps source curves produced0.12448 span/s seam velocity difference in actual imported samples.',original_key_angle_error=float(abs(q[::2]-a['angles']).max()),source_sha256=hashlib.sha256((P/'fit/motion.npz').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
