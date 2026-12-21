"""Mock motion-capture stage: emit a synthetic BVH for the rig inside a GLB (stand-in for MoCapAnything)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

from _common import bones_dfs, emit, import_glb, make_parser, reset_scene, script_args, single_armature  # noqa: E402
from animagic import bvh as bvhlib  # noqa: E402


def main() -> None:
    p = make_parser("mock fit")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=72)
    p.add_argument("--fps", type=float, default=24.0)
    p.add_argument("--amplitude", type=float, default=15.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(script_args())

    reset_scene()
    import_glb(a.input)
    arm = single_armature()
    bones = bones_dfs(arm)
    index = {b.name: i for i, b in enumerate(bones)}
    joints: list[bvhlib.Joint] = []
    for b in bones:
        parent = index[b.parent.name] if b.parent else None
        off = np.array(b.head_local) - (np.array(b.parent.head_local) if b.parent else 0.0)
        ch = ["Xposition", "Yposition", "Zposition", "Zrotation", "Xrotation", "Yrotation"] if parent is None \
            else ["Zrotation", "Xrotation", "Yrotation"]
        joints.append(bvhlib.Joint(name=b.name, offset=off, channels=ch, parent=parent))
    # index in the *joint* list differs from bone index once end sites are appended, so build children after
    for i, b in enumerate(bones):
        if b.parent:
            joints[index[b.parent.name]].children.append(i)
    for i, b in enumerate(bones):
        if not b.children:
            joints.append(bvhlib.Joint(name=b.name + "_end", offset=np.array(b.tail_local) - np.array(b.head_local),
                                       channels=[], parent=i, end_site=True))
            joints[i].children.append(len(joints) - 1)
    n_ch = bvhlib.assign_channel_starts(joints)

    rng = np.random.default_rng(a.seed)
    T = a.frames
    motion = np.zeros((T, n_ch))
    phases = rng.uniform(0, 2 * math.pi, size=(len(bones), 3))
    amps = rng.uniform(0.3, 1.0, size=(len(bones), 3)) * a.amplitude
    root_head = np.array(bones[0].head_local)
    for t in range(T):
        u = 2 * math.pi * t / T
        for i, j in enumerate(joints):
            if j.end_site:
                continue
            base = j.chan_start
            if j.parent is None:
                motion[t, base:base + 3] = root_head + np.array([0.0, 0.0, 0.03 * math.sin(u)])
                base += 3
                scale = 0.3
            else:
                scale = 1.0
            for k in range(3):
                motion[t, base + k] = scale * amps[i, k] * math.sin(u + phases[i, k])
    out = bvhlib.Bvh(joints=joints, frame_time=1.0 / a.fps, motion=motion)
    bvhlib.write(out, a.out)
    emit({"ok": True, "out": a.out, "frames": T, "fps": a.fps, "joints": len(bones), "up": "z"})


main()
