"""Refit saved goat observations using the repaired rig and shared solver policy."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.ik import solve_ik_views
from animagic.stages.refine import refine_and_cleanup
from animagic.stages.fit import build_bvh
from animagic.stages.cleanup import motion_vertices
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export, sha256
from animagic.stages.rig_quality import qualify
from experiments.repair_goat_surface import OUT


def main():
    dest=OUT/'motion';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():
        print('Reusing completed saved-track refit.',flush=True);return
    s=Settings(ik_iters=300,two_pass=True,cleanup='lock',motion_prior='none',contact_weight=0.,preview=False)
    torch.set_num_threads(2)
    rig=load_rig(OUT/'rig_data.npz')
    original=load_rig('runs/goat-fresh/rig/rig_data.npz')
    if not np.allclose(rig.verts_world,original.verts_world,atol=1e-6,rtol=0) or not np.array_equal(rig.faces,original.faces):
        raise ValueError('Saved track vertex indices no longer correspond')
    camera_path=Path('runs/goat-fresh/rig/turnaround/cameras.json')
    cameras=json.loads(camera_path.read_text());front=np.asarray(cameras['front'])
    q=qualify(s,OUT/'rig_data.npz',OUT/'rigged.glb',OUT/'quality',front=front)
    if q['status']!='passed':
        raise ValueError('Repair must pass rig and attachment checks before motion refit')
    concept=next(Path('runs/goat-fresh/concepts').glob('the-mountain-goat*'))
    source=concept/'track/clip_00/tracks.npz';z=dict(np.load(source))
    if 'vert_idx' not in z:
        z['vert_idx']=np.load(concept/'track/clip_00/queries.npz')['vert_idx']
    T=len(z['tracks']);fps=float(z['fps'])
    views=[dict(cams=PinholeCamera.from_blender(cameras['cameras']['side_high']),vert_idx=z['vert_idx'],
                tracks=z['tracks'].astype(float),visibility=z['visibility'],frame_map=np.arange(T),learn_camera=False,
                observation_mask=np.ones_like(z['visibility'],dtype=bool))]
    protocol={'new_generation':0,'rig':sha256(OUT/'rigged.glb'),'tracks':sha256(source),
              'camera':sha256(camera_path),'frames':T,'fps':fps,'iterations':s.ik_iters,
              'two_pass':s.two_pass,'cleanup':s.cleanup,'hard_track_rejections':False,
              'scope':'Refit saved video observations; no new video, tracking, or model.'}
    (dest/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    started=time.monotonic()
    first=solve_ik_views(rig,views,T,fps,dest/'solve.bvh',iters=s.ik_iters,log=lambda m:print(m,flush=True))
    refined=refine_and_cleanup(rig,views,first,settings=s,T=T,fps=fps,out_bvh=dest/'solve.bvh',
                               cleanup_bvh=dest/'cleanup.bvh',front=front,log=lambda m:print(m,flush=True))
    R,t=refined.R_world,refined.t_all
    bvh.write(build_bvh(rig,R,t,fps),dest/'anim.bvh')
    vcache.save(dest/'solver_bake.npz',motion_vertices(rig,R,t),rig.faces,fps=fps,up='z')
    exported=export_skeletal(s,OUT/'rigged.glb',dest/'anim.bvh',dest,preview=False,
                             bake_npz=dest/'bake.npz',log_dir=dest)
    quality=check_export(s,OUT/'rig_data.npz',{'glb':exported['out']},dest/'quality',frames=T,fps=fps,
                         playback='one-shot',expected=dest/'bake.npz',baseline=dest/'solve.bvh')
    result={'status':quality['status'],'quality':quality,'seconds':time.monotonic()-started,
            'first_reprojection_norm':first.reproj_norm,'final_reprojection_norm':refined.refined.reproj_norm,
            'cleanup':refined.cleaned['stats'] if refined.cleaned else None,'protocol':protocol}
    (dest/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('FINAL',quality['status'],quality['artifacts']['glb']['failed_checks'],flush=True)


if __name__=='__main__':
    main()
