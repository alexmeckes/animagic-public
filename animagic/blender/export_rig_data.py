"""Dump a rigged GLB's rest geometry, skeleton and skin weights to .npz for the numpy skeleton fitter."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

from _common import bones_dfs, emit, fail, import_glb, make_parser, mesh_objects, reset_scene, script_args, single_armature  # noqa: E402


def main() -> None:
    p = make_parser("export rig data")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(script_args())

    reset_scene()
    objs = import_glb(a.input)
    arm = single_armature()
    meshes = mesh_objects(objs)
    if not meshes:
        fail("no meshes")
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    bones = bones_dfs(arm)
    bidx = {b.name: i for i, b in enumerate(bones)}
    parents = np.array([bidx[b.parent.name] if b.parent else -1 for b in bones], dtype=np.int32)
    heads = np.array([list(b.head_local) for b in bones], dtype=np.float64)
    tails = np.array([list(b.tail_local) for b in bones], dtype=np.float64)
    rest_rot = np.array([[list(r) for r in b.matrix_local.to_3x3()] for b in bones], dtype=np.float64)
    arm_world = np.array(arm.matrix_world, dtype=np.float64)
    arm_inv = np.linalg.inv(arm_world)

    dg = bpy.context.evaluated_depsgraph_get()
    verts_w, weights, faces_all, objects = [], [], [], []
    v_total = 0
    for o in meshes:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        n = len(me.vertices)
        buf = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", buf)
        mw = np.array(ev.matrix_world, dtype=np.float64)
        vw = buf.reshape(n, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
        W = np.zeros((n, len(bones)), dtype=np.float32)
        gname = {g.index: g.name for g in o.vertex_groups}
        for vi, v in enumerate(me.vertices):
            for ge in v.groups:
                name = gname.get(ge.group)
                if name in bidx:
                    W[vi, bidx[name]] += ge.weight
        me.calc_loop_triangles()
        tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        faces_all.append(tris.reshape(-1, 3) + v_total)
        objects.append({"name": o.name, "v_offset": v_total, "v_count": n})
        v_total += n
        verts_w.append(vw)
        weights.append(W)
        ev.to_mesh_clear()
    verts_world = np.concatenate(verts_w, axis=0)
    verts_arm = verts_world @ arm_inv[:3, :3].T + arm_inv[:3, 3]
    W = np.concatenate(weights, axis=0)
    s = W.sum(1, keepdims=True)
    W = np.where(s > 1e-8, W / np.maximum(s, 1e-8), 0.0).astype(np.float32)
    faces = np.concatenate(faces_all, axis=0)
    np.savez_compressed(
        a.out,
        verts_world=verts_world.astype(np.float32), verts_arm=verts_arm.astype(np.float32),
        faces=faces.astype(np.int32), weights=W, heads=heads, tails=tails, rest_rot=rest_rot,
        parents=parents, arm_world=arm_world,
        bone_names=np.str_(json.dumps([b.name for b in bones])), objects=np.str_(json.dumps(objects)),
    )
    unweighted = int((W.sum(1) < 1e-6).sum())
    emit({"ok": True, "out": a.out, "n_verts": int(v_total), "n_faces": int(faces.shape[0]),
          "n_bones": len(bones), "unweighted_verts": unweighted, "bones": [b.name for b in bones]})


main()
