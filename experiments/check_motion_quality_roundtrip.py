"""Actual skeletal, morph, and Alembic quality-gate smoke check at 12 FPS."""
from pathlib import Path
import numpy as np
from animagic import bvh, vcache
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal, export_vertex_cache
from animagic.stages.motion_quality import check_export


def main():
    out=Path('experiments/out/motion_quality_workflow/roundtrip_12fps'); out.mkdir(parents=True,exist_ok=True)
    rig_path=Path('runs/raccoon-fresh/rig/rig_data.npz'); rigged=Path('runs/raccoon-fresh/rig/rigged.glb')
    rig=load_rig(rig_path); T=16
    R=np.tile(np.eye(3),(T,rig.n_bones,1,1)); t=np.zeros((T,rig.n_bones,3))
    bvh.write(build_bvh(rig,R,t,12),out/'rest.bvh')
    s=Settings(preview=False,backend='mock',video_provider='mock')
    r=export_skeletal(s,rigged,out/'rest.bvh',out/'skeletal',preview=False,bake_npz=out/'expected.npz',log_dir=out/'logs')
    q=check_export(s,rig_path,{'glb':r['out']},out/'quality',frames=T,fps=12,playback='one-shot',expected=out/'expected.npz')
    print('12FPS_SKELETAL',q['status'],q['artifacts']['glb'].get('failed_checks'),flush=True)
    assert q['status']=='passed'
    # A deforming target tests Alembic as well as morph GLB. Motion occurs before
    # the 1-second hold; the final stop remains exact.
    c=vcache.load(out/'expected.npz'); c['verts'][0,:,2]+=.002; c['verts'][1,:,2]+=.001
    vcache.save(out/'morph.npz',**c)
    m=export_vertex_cache(s,rigged,out/'morph.npz',out/'morph',preview=False,log_dir=out/'morph'/'logs')
    q2=check_export(s,rig_path,{'glb':m['glb'],'abc':m['abc']},out/'morph_quality',frames=T,fps=12,playback='one-shot',expected=out/'morph.npz')
    print('12FPS_VERTEX_CACHE',q2['status'],{k:(r.get('failed_checks'),r.get('error')) for k,r in q2['artifacts'].items()},flush=True)
    assert q2['status']=='passed'
    # Explicit zero-origin loop with a duplicate closure pose.
    frames = 17
    loop_R = np.tile(np.eye(3), (frames, rig.n_bones, 1, 1))
    loop_t = np.zeros((frames, rig.n_bones, 3))
    loop_t[:, :, 2] = (.001*(1-np.cos(np.arange(frames)*2*np.pi/(frames-1))))[:, None]
    bvh.write(build_bvh(rig, loop_R, loop_t, 12), out/'loop.bvh')
    loop = export_skeletal(s, rigged, out/'loop.bvh', out/'loop', loop=True, preview=False,
                           bake_npz=out/'loop_expected.npz', log_dir=out/'loop'/'logs')
    q3 = check_export(s, rig_path, {'glb': loop['out']}, out/'loop_quality', frames=frames, fps=12,
                      first_frame=0, playback='loop', expected=out/'loop_expected.npz')
    print('12FPS_LOOP', q3['status'], q3['artifacts']['glb'].get('failed_checks'), flush=True)
    assert q3['status'] == 'passed'


if __name__ == "__main__":
    main()
