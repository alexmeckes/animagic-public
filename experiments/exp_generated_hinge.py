"""Replay the latest cached Omni fox through the corrected production solve, without cloud calls."""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic import bvh
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.cleanup import cleanup_motion, gait_phase, motion_vertices
from animagic.stages.export import export_skeletal
from animagic.stages.fit import build_bvh
from animagic.stages.ik import hinge_axes_from_motion, pass2_inputs, solve_ik_views


def main():
    src=Path('runs/fox/concepts/the-fox-trots-forward-then-halts-and-looks-aroun--side_high--tex')
    out=Path('experiments/out/generated_hinge')
    out.mkdir(parents=True,exist_ok=True)
    rig=load_rig('runs/fox/rig/rig_data.npz')
    cj=Path('runs/fox/rig/turnaround/cameras.json')
    camera_data=json.loads(cj.read_text())
    cam=PinholeCamera.from_blender(camera_data['cameras']['side_high'])
    front=np.asarray(camera_data['front'])
    z=dict(np.load(src/'track/clip_00/tracks.npz'))
    T,fps=len(z['tracks']),float(z['fps'])
    views=[dict(cams=cam,vert_idx=z['vert_idx'],tracks=z['tracks'].astype(float),
                visibility=z['visibility'].copy(),frame_map=np.arange(T),learn_camera=False)]
    res=solve_ik_views(rig,views,T,fps,out/'pass1.bvh',iters=300)
    axes=hinge_axes_from_motion(res.R_world,rig.parents)
    pass2_inputs(rig,views,res,weights='global')
    res=solve_ik_views(rig,views,T,fps,out/'pass2.bvh',iters=300,hinge_axes=axes,w_hinge=2.0)
    # Match pipeline.py: keep the axes learned from pass 1 for the cleanup solve.
    cl=cleanup_motion(rig,res,views=views,T=T,fps=fps,out_bvh=out/'lock.bvh',front=front,
                      solve_kwargs=dict(hinge_axes=axes,w_hinge=2.0))
    final=out/'corrected.bvh'
    bvh.write(build_bvh(rig,cl['R_world'],cl['t_all'],fps),final)
    stats={'source':str(src),'cleanup':cl['stats'],
           'phase_first_72_frames':gait_phase(rig,motion_vertices(rig,cl['R_world'],cl['t_all']),front,frames=slice(0,72)),
           'previous_cleanup':json.loads((src/'manifest.json').read_text())['stages']['ik']['outputs']['cleanup']}
    (out/'results.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2),flush=True)
    settings=Settings(preview_size=640)
    exports={}
    for view in ['side_high','front']:
        exports[view]=export_skeletal(settings,Path('runs/fox/rig/rigged.glb'),final,out/view,
                                      bake_npz=out/view/'bake.npz',camera_json=cj,camera_view=view,
                                      follow_root=True,log_dir=out/view/'logs')
        print(view,'exported',flush=True)
    (out/'exports.json').write_text(json.dumps(exports,indent=2))


if __name__=='__main__':
    main()
