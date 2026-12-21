"""Independent per-segment and rendered-surface posture checks; no chest-only approval."""
import argparse
import json
from pathlib import Path
import numpy as np
from animagic import vcache
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.motion_quality import sha256
from experiments.salvage_body_posture import CORE, body_regions


def stats(values):
    return dict(mean=float(np.mean(values)),median=float(np.median(values)),
                max_abs=float(np.max(abs(values))),min=float(np.min(values)),max=float(np.max(values)))


def measure(rig,path,mesh=None):
    m=np.load(path);R=m['R'];P=m['t']+rig.heads;ix={n:i for i,n in enumerate(rig.bone_names)}
    forward=-R[:,ix['Hip'],:,1].copy();forward[:,2]=0;forward/=np.linalg.norm(forward,axis=1,keepdims=True)
    right=np.c_[-forward[:,1],forward[:,0],np.zeros(len(forward))]
    report={'motion_sha256':sha256(path),'bones':{},'surface_axes':{}}
    for n in CORE:
        up=R[:,ix[n],:,2]
        report['bones'][n]={'lateral_deg':stats(np.degrees(np.arctan2((up*right).sum(1),up[:,2]))),
                            'forward_deg':stats(np.degrees(np.arctan2((up*forward).sum(1),up[:,2])))}
    if mesh:
        cache=vcache.load(mesh);assert np.array_equal(cache['faces'],rig.faces) and len(cache['verts'])==len(R)
        vertices=vcache.to_zup(cache['verts'],cache['up']);report['surface_evidence']='reimported GLB'
        report['surface_sha256']=sha256(mesh)
    else:
        vertices=motion_vertices(rig,R,m['t']);report['surface_evidence']='saved motion evaluated through fixed skin'
    centers=np.stack([vertices[:,ids].mean(1) for ids in body_regions(rig)],1)
    for j,n in [(1,'pelvis_to_chest'),(2,'pelvis_to_head')]:
        axis=centers[:,j]-centers[:,0]
        report['surface_axes'][n]={'lateral_deg':stats(np.degrees(np.arctan2((axis*right).sum(1),axis[:,2]))),
                                   'forward_deg':stats(np.degrees(np.arctan2((axis*forward).sum(1),axis[:,2])))}
    return report


def main(out,baseline,mesh=None,baseline_mesh=None):
    rig_path=Path('experiments/out/salvage_run_pilot/conditioned_run_final/rig_data.npz');rig=load_rig(rig_path)
    before=measure(rig,baseline/'motion.npz',baseline_mesh)
    after=measure(rig,out/'motion.npz',mesh)
    report=dict(status='needs_visual_and_deformation_review',skin_sha256=sha256(rig_path),baseline=before,candidate=after,
                definition='Every core bone and fixed skinned pelvis/chest/head region, in a shared horizontal pelvis frame. Forward pitch is reported separately from lateral lean.',
                limits='Experimental posture diagnostics, not dynamic balance, self-collision, skin or final animation approval.')
    (out/'whole_body_posture.json').write_text(json.dumps(report,indent=2)+'\n')
    for label,r in [('before',before),('after',after)]:
        print(label,{n:[round(v['lateral_deg']['median'],2),round(v['lateral_deg']['max_abs'],2)] for n,v in {**r['bones'],**r['surface_axes']}.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('baseline',type=Path);p.add_argument('--mesh',type=Path);p.add_argument('--baseline-mesh',type=Path)
    a=p.parse_args();main(a.out,a.baseline,a.mesh,a.baseline_mesh)
