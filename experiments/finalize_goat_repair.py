"""Deliver the narrow skin repair with a deliberate stop and floor clearance.

The constraint trial remains a rejected experiment. This version keeps recovered
joint rotations up to the documented settling interval; root-height changes do
not change the shape of the skinned mesh.
"""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from animagic import bvh, vcache
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import fk
from animagic.stages.export import export_skeletal
from animagic.stages.fit import build_bvh
from animagic.stages.ik import params_from_result
from animagic.stages.motion_quality import check_export, evaluate_mesh, sha256
from experiments.repair_goat import OUT, CONCEPT


def main():
    rig = load_rig(OUT/'rig_data.npz')
    source = CONCEPT/'fit/anim.bvh'
    motion = bvh.load(source)
    p, r = bvh.forward_kinematics(motion)
    order = [motion.index(n) for n in rig.bone_names]
    local, root = params_from_result(rig, r[:, order], p[:, order]-rig.heads)
    T, fps = len(local), motion.fps
    settle, hold = round(6*fps), round(6.75*fps)
    blend = np.clip((np.arange(T)-settle)/(hold-settle), 0, 1)
    blend = blend*blend*(3-2*blend)
    for b in range(rig.n_bones):
        q = Rotation.from_rotvec(local[:, b])
        target = Rotation.from_rotvec(local[hold:, b]).mean()
        local[:, b] = (q*Rotation.from_rotvec((q.inv()*target).as_rotvec()*blend[:, None])).as_rotvec()
    root = root*(1-blend[:, None])+np.median(root[hold:], axis=0)*blend[:, None]
    R, trans = fk(rig, local, root)
    verts = motion_vertices(rig, R, trans)
    floor = rig.verts_world[:, 2].min()
    needed = np.maximum(0, floor+.0001*rig.diag-verts[:, :, 2].min(1))
    # Smooth upward envelope: never conceal penetration by moving the floor.
    lift = np.maximum(needed, gaussian_filter1d(maximum_filter1d(needed, size=5), 1))
    lift[hold:] = lift[hold:].max()
    root += lift[:, None]*np.linalg.solve(rig.arm_world[:3, :3], [0., 0., 1.])
    R, trans = fk(rig, local, root)
    verts = motion_vertices(rig, R, trans)
    bvh.write(build_bvh(rig, R, trans, fps), OUT/'goat_repaired.bvh')
    vcache.save(OUT/'final_bake.npz', verts, rig.faces, fps=fps, up='z')
    dest = OUT/'final'; dest.mkdir(exist_ok=True)
    s = Settings()
    export = export_skeletal(s, OUT/'rigged.glb', OUT/'goat_repaired.bvh', dest,
                             preview=False, bake_npz=dest/'bake.npz', log_dir=dest)
    quality = check_export(s, OUT/'rig_data.npz', {'glb': export['out']}, dest/'quality',
                           frames=T, fps=fps, playback='one-shot', expected=dest/'bake.npz')
    report = {'status': quality['status'], 'files': {'glb': export['out'], 'bvh': str(OUT/'goat_repaired.bvh'),
              'neutral_blend': str(OUT/'goat_repaired.blend'), 'neutral_glb': str(OUT/'rigged.glb')},
              'source_motion_sha256': sha256(source), 'source_rig_sha256': sha256('runs/goat-fresh/rig/rigged.glb'),
              'authored_settle_seconds': [settle/fps, hold/fps], 'max_root_lift_pct_diag': float(lift.max()/rig.diag*100),
              'local_rotations_before_settle': 'unchanged from recovered motion',
              'limitations': ['Foot sliding remains; floor clearance is not a planted-contact solve.',
                              'Missing source quarter-turn has not been invented.',
                              'Rig repair is specific to the goat; not promoted to the general pipeline.'],
              'quality': quality}
    (OUT/'result.json').write_text(json.dumps(report, indent=2))
    print(quality['status'], flush=True)


if __name__ == '__main__':
    main()
