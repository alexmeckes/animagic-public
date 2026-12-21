"""Cached-input ablations of occlusion and explicit-rejection policies."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.ik import solve_ik_views
from animagic.stages.refine import refine_and_cleanup
from animagic.stages.motion_quality import evaluate_mesh, load_baseline, sha256

OUT = Path('experiments/out/visibility_repair')


def main(cases, policy="all_invisible"):
    output = OUT if policy == "all_invisible" else Path("experiments/out/rejection_mask_repair")
    torch.set_num_threads(2)
    for case in cases:
        dest=output/case;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'result.json').exists():
            print(case,'cached',flush=True);continue
        truth=None
        if case in ('goat','jump','walk_stop'):
            char='goat-fresh' if case=='goat' else 'raccoon-fresh'
            prefix={'goat':'the-mountain-goat','jump':'the-raccoon-lowers','walk_stop':'the-raccoon-walks'}[case]
            src=next(Path(f'runs/{char}/concepts').glob(prefix+'*'))
            old=src/'fit/anim.bvh';before=src/'ik/all_clips.bvh';track=src/'track/clip_00/tracks.npz'
        else:
            char,action=('pear','preset:biped:walk.001') if case=='biped' else ('fox',case)
            src=Path(f'runs/{char}/validate/{action}_side_high_tracking_shared')
            old=src/'ik_cleanup.bvh';before=src/'ik_tracked.bvh';track=src/'track/tracks.npz'
        rig_path=Path(f'runs/{char}/rig/rig_data.npz');rig=load_rig(rig_path)
        cj=json.loads(Path(f'runs/{char}/rig/turnaround/cameras.json').read_text())
        cam=PinholeCamera.from_blender(cj['cameras']['side_high']);z=np.load(track)
        frames=len(z['tracks']);fps=float(z['fps'])
        views=[dict(cams=cam,tracks=z['tracks'].astype(float),visibility=z['visibility'],vert_idx=z['vert_idx'],frame_map=np.arange(frames))]
        if case in ('walk','run','biped'):
            from animagic.ground_truth import align_vertices
            source_rig=src/'gt_rig_data.npz' if char=='pear' else Path('experiments/out/sv4d_fox/source_rig.npz')
            truth,_=align_vertices(rig,load_rig(source_rig),vcache.load(src/'gt_verts.npz')['verts'])
        start=time.monotonic();kwargs={'vis_floor':0.} if policy == 'all_invisible' else {}
        if policy == 'rejected_only':
            from animagic.stages.track import load_tracks
            saved=load_tracks(track)
            if 'observation_mask' not in saved:
                raise RuntimeError(f'Cannot prove hard rejections for {case}')
            views[0]['observation_mask']=saved['observation_mask']
        first=solve_ik_views(rig,views,frames,fps,dest/'first.bvh',iters=300,**kwargs)
        result=refine_and_cleanup(rig,views,first,settings=Settings(ik_iters=300,cleanup='lock',hard_track_rejections=policy == 'rejected_only'),T=frames,fps=fps,
            out_bvh=dest/'before_cleanup.bvh',cleanup_bvh=dest/'cleanup.bvh',front=np.array(cj['front']),solve_kwargs=kwargs)
        bvh.write(build_bvh(rig,result.R_world,result.t_all,fps),dest/'animation.bvh')
        v=motion_vertices(rig,result.R_world,result.t_all)
        vcache.save(dest/'bake.npz',v,rig.faces,fps=fps,up='z')
        mode='one-shot' if truth is None else 'loop'
        report={'case':case,'seconds':time.monotonic()-start,'change':{'policy':policy,**kwargs},'baseline':str(old),
                'input_hashes':{str(p):sha256(p) for p in (rig_path,track,before,old)},
                'zero_visibility_fraction':float((z['visibility']==0).mean()),
                'before':evaluate_mesh(rig,load_baseline(rig,old),playback=mode),
                'candidate':evaluate_mesh(rig,vcache.load(dest/'bake.npz'),playback=mode),
                'first_reproj_px':first.reproj_px_median,'refined_reproj_px':result.refined.reproj_px_median}
        if truth is not None:
            offset=result.cleaned['offset']@rig.arm_world[:3,:3].T
            old_v=load_baseline(rig,old)['verts']
            report['gt_error_pct_diag']={'before':float(np.linalg.norm(old_v[1:]-truth[1:],axis=-1).mean()/rig.diag*100),
                'candidate':float(np.linalg.norm((v-offset[:,None])[1:]-truth[1:],axis=-1).mean()/rig.diag*100)}
        (dest/'result.json').write_text(json.dumps(report,indent=2))
        def brief(q):
            return {'floor':q['checks']['ground_penetration']['peak'],
                'end':q['checks']['playback'].get('peak_vertex_speed_pct_diag_per_second'),
                'strain':[round(p['checks']['edge_strain_pct']['peak'],2) for p in q['paws']]}
        print(case,json.dumps({'before':brief(report['before']),'candidate':brief(report['candidate']),
                               'gt':report.get('gt_error_pct_diag'),'seconds':report['seconds']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('cases',nargs='+');parser.add_argument('--policy',choices=['all_invisible','rejected_only'],default='all_invisible');args=parser.parse_args();main(args.cases,args.policy)
