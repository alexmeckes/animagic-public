"""Evaluate the clean leg geometry on the authored poses and export the run."""
from pathlib import Path
import numpy as np
from animagic import bvh
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.blender_runner import run_script
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export
from animagic.stages.cleanup import motion_vertices
from experiments.author_salvage_run import OUT as BASE, FPS, PERIOD, authored_pose, dump
from experiments.repair_salvage_skin import strain_report
from experiments.preserve_salvage_mesh import preserve

OUT=BASE/'rebuilt'


def main():
    run_script(Settings(),'export_rig_data',input=str(OUT/'rigged.glb'),out=str(OUT/'rig_data.npz'),log_path=OUT/'extract.log')
    rig=load_rig(OUT/'rig_data.npz');n=round(FPS*PERIOD)
    poses=[authored_pose(rig,i/n) for i in range(n)]
    profiles=[authored_pose(rig,0,mode) for mode in ['standing','crouch','raised_knee']]
    R,t=np.array([p[0] for p in poses]),np.array([p[1] for p in poses])
    pr,pt=np.array([p[0] for p in profiles]),np.array([p[1] for p in profiles])
    np.savez_compressed(OUT/'solve.npz',R=R,t=t,fps=FPS)
    np.savez_compressed(OUT/'pose_checks.npz',R=pr,t=pt)
    dump(OUT/'pose_controls.json',{'source':'Authored key poses with analytical two-bone IK; no video input',
        'named_poses':[p[2] for p in profiles],'run':[p[2] for p in poses]})
    bvh.write(build_bvh(rig,np.r_[R,R[:1]],np.r_[t,t[:1]],FPS),OUT/'run.bvh')
    exported=export_skeletal(Settings(),OUT/'rigged.glb',OUT/'run.bvh',OUT,preview=False,loop=True,bake_npz=OUT/'bake.npz',log_dir=OUT)
    preserve(OUT/'rigged.glb',OUT/'animated.glb')
    q=check_export(Settings(),OUT/'rig_data.npz',{'glb':exported['out']},OUT/'quality',frames=n+1,fps=FPS,
        playback='loop',expected=OUT/'bake.npz',first_frame=0)
    dump(OUT/'result.json',{'status':q['status'],'quality':str(q['report']),'export':str(exported['out']),
        'authored':True,'video_motion_used':False,'duration_seconds':PERIOD,'frames':n,'fps':FPS,
        'stance_fraction':.32,'belt_speed_model_units_per_second':.15/(.32*PERIOD),
        'run_skin':strain_report(rig,motion_vertices(rig,R,t)),
        'named_pose_skin':strain_report(rig,motion_vertices(rig,pr,pt)),
        'scope':'Authored run with corrected knee/ankle pivots and rebuilt lower-trouser geometry. Original source untouched.'})
    print(OUT/'result.json',flush=True)


if __name__=='__main__':main()
