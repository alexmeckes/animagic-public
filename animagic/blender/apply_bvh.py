"""Apply a BVH animation to the armature inside a rigged GLB, then export the animated GLB.

Retargeting is done in world-space deltas: for each frame the BVH forward kinematics gives
every joint's world rotation relative to its rest pose; that delta is composed onto the GLB
bone's rest orientation. This makes the result independent of bone roll conventions, which
differ between BVH importers and glTF auto-riggers. Bone lengths come from the GLB rig, so
nothing stretches even if the BVH offsets are in different units.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from _common import (add_camera, add_lights, sample_points, setup_render, bake_vertices, bones_dfs, emit, ensure_materials,  # noqa: E402
                     export_glb, fail, import_glb, make_parser, mesh_objects, render_animation_mp4,
                     reset_scene, script_args, setup_world, single_armature, view_direction, world_bbox)
from animagic import bvh as bvhlib  # noqa: E402
from animagic import vcache  # noqa: E402

PREFIX_SEPARATORS = (":", "|", "/")


def canon(name: str) -> str:
    n = name
    for sep in PREFIX_SEPARATORS:
        if sep in n:
            n = n.split(sep)[-1]
    return n.lower().replace(" ", "").replace("-", "_").replace(".", "_")


def map_joints(bvh: bvhlib.Bvh, bone_names: list[str]) -> dict[str, int]:
    """bone name -> BVH joint index. Exact, then canonicalised, then DFS-order fallback."""
    real = bvh.real_joints()
    by_name = {bvh.joints[i].name: i for i in real}
    mapping = {b: by_name[b] for b in bone_names if b in by_name}
    if len(mapping) >= max(1, len(bone_names) // 2):
        return mapping
    by_canon = {canon(bvh.joints[i].name): i for i in real}
    mapping = {b: by_canon[canon(b)] for b in bone_names if canon(b) in by_canon}
    if len(mapping) >= max(1, len(bone_names) // 2):
        return mapping
    if len(real) == len(bone_names):
        return {b: real[k] for k, b in enumerate(bone_names)}
    return mapping


def up_matrix(up: str) -> np.ndarray:
    if up == "z":
        return np.eye(3)
    # y-up -> z-up: (x, y, z) -> (x, -z, y)
    return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def main() -> None:
    p = make_parser("apply bvh")
    p.add_argument("--input", required=True, help="rigged GLB")
    p.add_argument("--bvh", required=True)
    p.add_argument("--out", required=True, help="animated GLB")
    p.add_argument("--bake-npz", default=None, help="also bake evaluated vertices to this .npz")
    p.add_argument("--preview", default=None, help="also render an MP4 preview to this path")
    p.add_argument("--bvh-up", default="z", choices=["y", "z"])
    p.add_argument("--position-mode", default="absolute", choices=["absolute", "offset"])
    p.add_argument("--preview-size", type=int, default=512)
    p.add_argument("--camera-json", default=None, help="render the preview from this saved turnaround camera")
    p.add_argument("--camera-view", default="three_quarter")
    p.add_argument("--follow-root", action="store_true", help="preview camera follows the root's horizontal travel")
    p.add_argument("--preview-ground-z", type=float, default=None, help="review-only floor height; excluded from the asset export")
    p.add_argument("--loop", action="store_true", help="closed cycle: zero-time first key, closure key kept in GLB and omitted from preview")
    a = p.parse_args(script_args())

    reset_scene()
    objs = import_glb(a.input)
    arm = single_armature()
    meshes = mesh_objects(objs)
    bvh = bvhlib.load(a.bvh)
    if bvh.n_frames == 0:
        fail("BVH has no frames")
    bones = bones_dfs(arm)
    mapping = map_joints(bvh, [b.name for b in bones])
    if not mapping:
        fail(f"could not map any BVH joints to bones; bones={[b.name for b in bones][:10]} "
             f"joints={[bvh.joints[i].name for i in bvh.real_joints()][:10]}")

    R_up = up_matrix(a.bvh_up)
    P, R = bvhlib.forward_kinematics(bvh, position_mode=a.position_mode)
    P = P @ R_up.T
    R = np.einsum("ij,tajk,lk->tail", R_up, R, R_up)
    rest = bvh.rest_positions() @ R_up.T

    # scale/translation alignment from rest joints (robust to cm/m mismatches)
    mapped = [(b, mapping[b.name]) for b in bones if b.name in mapping]
    glb_pts = np.array([np.array(b.head_local) for b, _ in mapped])
    bvh_pts = np.array([rest[j] for _, j in mapped])
    scale = 1.0
    if len(mapped) > 1:
        g_rms = np.sqrt(((glb_pts - glb_pts.mean(0)) ** 2).sum(1).mean())
        b_rms = np.sqrt(((bvh_pts - bvh_pts.mean(0)) ** 2).sum(1).mean())
        if b_rms > 1e-9 and g_rms > 1e-9:
            scale = float(g_rms / b_rms)
    root_bone, root_joint = mapped[0]
    t_align = np.array(root_bone.head_local) - scale * rest[root_joint]

    T = bvh.n_frames
    first_frame = 0 if a.loop else 1
    last_frame = first_frame + T - 1
    preview_last = last_frame - 1 if a.loop else last_frame
    if a.loop:
        span = max(float(np.linalg.norm(np.ptp(rest, axis=0))), 1e-6)
        if T < 3 or np.max(np.linalg.norm(P[-1]-P[0], axis=-1))/span > 1e-5 or np.max(np.abs(R[-1]-R[0])) > 1e-5:
            fail("Loop BVH must contain a matching final closure pose; validate motion before exporting")
    pbones = arm.pose.bones
    for pb in pbones:
        pb.rotation_mode = "QUATERNION"
    max_root_err = 0.0
    for t in range(T):
        pose_M: dict[str, Matrix] = {}
        frame = t + first_frame
        for b in bones:
            parent = b.parent
            parent_M = pose_M[parent.name] if parent else None
            rest_rot = b.matrix_local.to_3x3()
            j = mapping.get(b.name)
            if j is None:
                if parent is None:
                    pose_M[b.name] = b.matrix_local.copy()
                else:
                    pose_M[b.name] = parent_M @ (parent.matrix_local.inverted() @ b.matrix_local)
                continue
            D = Matrix(R[t, j].tolist())
            rot = (D @ rest_rot).to_4x4()
            if parent is None:
                pos = Vector((scale * P[t, j] + t_align).tolist())
            else:
                rel = parent.matrix_local.inverted() @ b.head_local
                pos = parent_M @ rel
            M = Matrix.Translation(pos) @ rot
            pose_M[b.name] = M
            if parent is None:
                basis = b.convert_local_to_pose(M, b.matrix_local, invert=True)
            else:
                basis = b.convert_local_to_pose(M, b.matrix_local, parent_matrix=parent_M,
                                                parent_matrix_local=parent.matrix_local, invert=True)
            pb = pbones[b.name]
            pb.matrix_basis = basis
            pb.keyframe_insert("location", frame=frame)
            pb.keyframe_insert("rotation_quaternion", frame=frame)
            if t == 0 and parent is None:
                bpy.context.view_layer.update()
    scene = bpy.context.scene
    fps = float(bvh.fps)
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = scene.render.fps / fps
    scene.frame_start = first_frame
    scene.frame_end = last_frame

    # Verification at the first key (zero for loops, one for existing exports).
    scene.frame_set(first_frame)
    bpy.context.view_layer.update()
    root_pb = pbones[root_bone.name]
    expected = scale * P[0, root_joint] + t_align
    max_root_err = float(np.linalg.norm(np.array(root_pb.head) - expected))

    export_glb(a.out, animations=True)
    result = {"ok": True, "out": a.out, "frames": T, "fps": fps, "mapped_bones": len(mapping),
              "total_bones": len(bones), "loop": a.loop, "first_key_seconds": first_frame / fps,
              "duration_seconds": (T-1) / fps if a.loop else T / fps, "scale": scale, "root_head_error": max_root_err,
              "unmapped_bones": [b.name for b in bones if b.name not in mapping][:20]}
    if a.bake_npz:
        verts, faces, counts = bake_vertices(meshes, first_frame, last_frame)
        vcache.save(a.bake_npz, verts, faces, fps=fps, up="z", objects=counts)
        result["bake_npz"] = a.bake_npz
        result["n_verts"] = int(verts.shape[1])
    if a.preview:
        ensure_materials(meshes)
        setup_world()
        add_lights()
        scene.frame_set(first_frame)
        mn, mx = world_bbox(meshes)
        center = (mn + mx) / 2.0
        if a.preview_ground_z is not None:
            # Added after GLB export and mesh baking; this is a review aid only.
            bpy.ops.mesh.primitive_plane_add(size=20*(mx-mn).length, location=(center.x, center.y, a.preview_ground_z))
            ground = bpy.context.object
            mat = bpy.data.materials.new('Review ground')
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            checker = nodes.new('ShaderNodeTexChecker')
            checker.inputs['Color1'].default_value = (.18, .20, .23, 1)
            checker.inputs['Color2'].default_value = (.24, .26, .29, 1)
            checker.inputs['Scale'].default_value = 80
            mat.node_tree.links.new(checker.outputs['Color'], nodes.get('Principled BSDF').inputs['Base Color'])
            ground.data.materials.append(mat)
        if a.camera_json:
            import json
            from _common import build_camera
            params = json.load(open(a.camera_json))["cameras"][a.camera_view]
            cam = build_camera(params)
            if a.follow_root:  # keyframe the camera to travel with the root (horizontal only), so a walking
                base = np.array(cam.location)  # character stays in frame
                p0 = None
                for f in range(first_frame, last_frame + 1):
                    scene.frame_set(f)
                    bpy.context.view_layer.update()
                    head = np.array(arm.matrix_world @ root_pb.head)
                    p0 = head if p0 is None else p0
                    off = head - p0
                    cam.location = (base[0] + off[0], base[1] + off[1], base[2])
                    cam.keyframe_insert("location", frame=f)
            setup_render(size=a.preview_size, samples=8)
            r = scene.render
            r.resolution_x, r.resolution_y = params["resolution"]
            r.resolution_percentage = int(round(100 * a.preview_size / max(params["resolution"])))
            render_animation_mp4(a.preview, first_frame, preview_last, fps, size=None)
        else:
            frames = sorted(set(int(round(x)) for x in np.linspace(first_frame, last_frame, num=min(T, 12))))
            add_camera(center, view_direction("three_quarter"), (mx - mn).length, points=sample_points(meshes, frames),
                       margin=1.25)
            render_animation_mp4(a.preview, first_frame, preview_last, fps, size=a.preview_size)
        result["preview"] = a.preview
    emit(result)


main()
