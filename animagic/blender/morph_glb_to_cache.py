"""Convert a GLB whose animation is stored as per-frame morph targets (R-DMesh output) into a vertex cache."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

from _common import emit, fail, import_glb, make_parser, mesh_objects, reset_scene, script_args  # noqa: E402
from animagic import vcache  # noqa: E402


def key_order(name: str) -> tuple:
    m = re.search(r"(\d+)\s*$", name)
    return (0, int(m.group(1))) if m else (1, name)


def main() -> None:
    p = make_parser("morph glb to cache")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, required=True)
    a = p.parse_args(script_args())

    reset_scene()
    objs = import_glb(a.input)
    meshes = [o for o in mesh_objects(objs) if o.data.shape_keys and len(o.data.shape_keys.key_blocks) > 1]
    if not meshes:
        fail("GLB has no meshes with shape keys")
    frames_all, basis_all, faces_all, objects = [], [], [], []
    v_total = 0
    n_frames = None
    for o in meshes:
        kb = o.data.shape_keys.key_blocks
        basis = kb[0]
        keys = sorted(list(kb)[1:], key=lambda k: key_order(k.name))
        if n_frames is None:
            n_frames = len(keys)
        elif len(keys) != n_frames:
            fail(f"objects disagree on frame count: {n_frames} vs {len(keys)}")
        n = len(o.data.vertices)
        mw = np.array(o.matrix_world, dtype=np.float64)

        def coords(block):
            buf = np.empty(n * 3, dtype=np.float32)
            block.data.foreach_get("co", buf)
            return buf.reshape(n, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]

        basis_all.append(coords(basis))
        frames_all.append(np.stack([coords(k) for k in keys], axis=0))
        me = o.data
        me.calc_loop_triangles()
        tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        faces_all.append(tris.reshape(-1, 3) + v_total)
        objects.append({"name": o.name, "v_offset": v_total, "v_count": n, "keys": [k.name for k in keys]})
        v_total += n
    verts = np.concatenate(frames_all, axis=1)
    basis = np.concatenate(basis_all, axis=0)
    faces = np.concatenate(faces_all, axis=0)
    vcache.save(a.out, verts, faces, fps=a.fps, up="z", objects=objects, extra={"basis": basis.astype(np.float32)})
    emit({"ok": True, "out": a.out, "frames": int(verts.shape[0]), "n_verts": int(v_total)})


main()
