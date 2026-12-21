"""Deterministic complete-cycle selection, with original seam errors retained."""
import numpy as np
from scipy.spatial.transform import Rotation


def choose_cycle(rotations, positions, height, start_frame, period_bounds):
    r=np.asarray(rotations);p=np.asarray(positions);lo,hi=period_bounds
    if height<=0 or not 2<=lo<=hi or start_frame<1 or r.shape[:2]!=p.shape[:2]:
        raise ValueError('Invalid cycle selection contract')
    candidates=[]
    legs=[1,2,3,5,6,7]
    for start in range(start_frame,len(r)-lo):
        for length in range(lo,hi+1):
            end=start+length
            if end>=len(r)-1:continue
            variation=Rotation.from_matrix((r[start:end,legs]@r[start,legs].transpose(0,2,1)).reshape(-1,3,3)).magnitude()
            if np.degrees(variation).max()<10:continue
            mismatch=np.degrees(Rotation.from_matrix(r[end]@r[start].transpose(0,2,1)).magnitude())
            pos=np.linalg.norm(p[end]-p[start],axis=-1)/height
            before=Rotation.from_matrix(r[start+1]@r[start-1].transpose(0,2,1)).as_rotvec()
            after=Rotation.from_matrix(r[end+1]@r[end-1].transpose(0,2,1)).as_rotvec()
            velocity=float(np.linalg.norm(after-before,axis=-1).mean())
            score=float(np.mean(mismatch[legs])+.25*np.mean(mismatch)+100*np.mean(pos)+5*velocity)
            candidates.append((score,start,end,float(mismatch.max()),float(pos.max())))
    if not candidates:raise ValueError('No non-static complete-cycle candidate in reviewed interval')
    score,start,end,rotation,position=min(candidates)
    return dict(start=start,end=end,length=end-start,candidates=len(candidates),score=score,
                original_boundary_rotation_max_deg=rotation,
                original_boundary_joint_distance_fraction_height_max=position,
                method='Closest repeat in reviewed steady interval with fixed period bounds. Original seam errors retained before appending first pose at duration.')
