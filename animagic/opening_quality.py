"""Opening reference gate on actual exported triangle corners, including subframes."""
from pathlib import Path
import json
import numpy as np
from . import vcache
from .rig import load_rig
from .opening_pose import read_profile,fk
from .measurements import digest


def check_exported_opening(rig_path,profile_path,cache_path,out,*,first_frame=1):
    rig=load_rig(rig_path);p=read_profile(profile_path,rig,rig_path)
    z=np.load(cache_path);ref=np.load(p.reference.path);G=ref['R'];P=fk(rig,G[None],ref['root'][None])[0]
    cf=rig.weights[:,:,None]*(rig.verts_arm[:,None]-rig.heads[None])
    reference=np.einsum('jab,njb->na',G,cf)+rig.weights@P
    reference=(np.c_[reference,np.ones(len(reference))]@rig.arm_world.T)[:,:3]
    V=vcache.to_zup(z['verts'],str(z['up']));f=z['faces']
    times=(z['sample_frames']-first_frame)/p.fps
    mask=(times>=-1e-7)&(times<=p.check_until/p.fps+1e-7)
    rate=float(z['fps'])
    expected=int(round(p.check_until/p.fps*rate))+1
    coverage=bool(rate>=p.fps and mask.sum()==expected and
        np.allclose(times[mask],np.arange(expected)/rate,atol=1e-7))
    topology=f.shape==rig.faces.shape and len(np.unique(f))==V.shape[1] and len(np.unique(rig.faces))==len(reference)
    error=None
    if topology and coverage:
        error=np.linalg.norm(V[mask][:,f]-reference[rig.faces],axis=-1).reshape(mask.sum(),-1).max(1)/rig.diag*100
    threshold=.5
    peak=float(error.max()) if error is not None else None
    report=dict(passed=bool(peak is not None and np.isfinite(peak) and peak<=threshold),peak_pct_diag=peak,
        threshold_pct_diag=threshold,complete_ordered_corner_coverage=bool(topology),interval_coverage=coverage,
        samples=int(mask.sum()),interval_seconds=[0,p.check_until/p.fps],
        scope='Actual reimported mesh vs pinned static opening reference; ordered triangle corners permit seam splits. No general rig/weight correspondence or natural-motion claim.',
        inputs={str(Path(x).resolve()):digest(x) for x in [rig_path,profile_path,cache_path,p.reference.path,p.reference_image.path,p.source.path,__file__]})
    Path(out).write_text(json.dumps(report,indent=2)+'\n')
    return dict(passed=report['passed'],peak=peak,threshold=threshold,samples=int(mask.sum()),report=str(out))
