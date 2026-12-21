"""Periodic spline resampling and subframe-grounded export of the repaired run."""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from animagic import bvh, vcache
from animagic.rig import load_rig
from animagic.config import Settings
from animagic.stages.ik import params_from_result
from animagic.stages.contact_cleanup import fk
from animagic.stages.cleanup import motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export
from experiments.refit_salvage_balance import dump

SOURCE=Path('experiments/out/salvage_run_pilot/final_repair')
SKIN=Path('experiments/out/salvage_run_pilot/skin_refined')
OUT=Path('experiments/out/salvage_run_pilot/final_repair_smooth')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rig=load_rig(SKIN/'rig_data.npz');s=np.load(SOURCE/'solve.npz')
    local,root=params_from_result(rig,s['R'],s['t']);T=len(local);fps=int(s['fps'])*3
    matrices=Rotation.from_rotvec(local.reshape(-1,3)).as_matrix().reshape(T,rig.n_bones,3,3)
    anchor=matrices[0]
    relative=Rotation.from_matrix((anchor.transpose(0,2,1)[None]@matrices).reshape(-1,3,3)).as_rotvec().reshape(T,rig.n_bones,3)
    sample=np.arange(T*3)/3
    rel=CubicSpline(np.arange(T+1),np.r_[relative,relative[:1]],axis=0,bc_type='periodic')(sample)
    matrices=anchor[None]@Rotation.from_rotvec(rel.reshape(-1,3)).as_matrix().reshape(len(sample),rig.n_bones,3,3)
    aa=Rotation.from_matrix(matrices.reshape(-1,3,3)).as_rotvec().reshape(len(sample),rig.n_bones,3)
    rt=CubicSpline(np.arange(T+1),np.r_[root,root[:1]],axis=0,bc_type='periodic')(sample)
    R,t=fk(rig,aa,rt);v=motion_vertices(rig,R,t);floor=rig.verts_world[:,2].min()
    needed=np.maximum(floor+.0004*rig.diag-v[:,:,2].min(1),0)
    # A smooth periodic upper envelope, with enough clearance for interpolation.
    lift=gaussian_filter1d(maximum_filter1d(needed,size=9,mode='wrap'),1.5,mode='wrap')
    lift+=max(0,float((needed-lift).max()))
    t[:,:,2]+=lift[:,None]
    np.savez_compressed(OUT/'solve.npz',R=R,t=t,fps=fps)
    bvh.write(build_bvh(rig,np.r_[R,R[:1]],np.r_[t,t[:1]],fps),OUT/'run.bvh')
    exported=export_skeletal(Settings(),SKIN/'rigged.glb',OUT/'run.bvh',OUT,preview=False,
        loop=True,bake_npz=OUT/'bake.npz',log_dir=OUT)
    quality=check_export(Settings(),SKIN/'rig_data.npz',{'glb':exported['out']},OUT/'quality',
        frames=len(R)+1,fps=fps,playback='loop',expected=OUT/'bake.npz',first_frame=0)
    dump(OUT/'result.json',{'status':quality['status'],'quality':str(quality['report']),
        'export':str(exported['out']),'source':str(SOURCE),'frames':len(R),'fps':fps,
        'duration_seconds':len(R)/fps,'max_added_clearance_lift':float(lift.max()),
        'method':'Periodic cubic interpolation of local relative rotations and root path; periodic root-height envelope.'})
    print(OUT/'result.json',flush=True)


if __name__=='__main__':main()
