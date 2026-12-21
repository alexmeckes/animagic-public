"""Turn a vertex cache (.npz) into a deliverable: Alembic vertex cache, optional GLB with morph targets, preview MP4."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

from _common import (add_camera, add_lights, sample_points, setup_render, emit, ensure_materials, export_glb, fail, import_glb,  # noqa: E402
                     iter_fcurves, make_parser, mesh_objects, render_animation_mp4, reset_scene, script_args,
                     setup_world, view_direction, world_bbox)
from animagic import vcache  # noqa: E402


def rebuild_mesh_from_cache(cache: dict, verts_z: np.ndarray):
    for o in list(bpy.data.objects):
        if o.type == "MESH":
            bpy.data.objects.remove(o)
    me = bpy.data.meshes.new("CacheMesh")
    me.from_pydata([tuple(v) for v in verts_z[0]], [], [tuple(int(i) for i in f) for f in cache["faces"]])
    me.update()
    o = bpy.data.objects.new("CacheMesh", me)
    bpy.context.scene.collection.objects.link(o)
    return [o]


def main() -> None:
    p = make_parser("apply vertex cache")
    p.add_argument("--input", required=True, help="source GLB (topology + materials)")
    p.add_argument("--cache", required=True, help="vertex cache .npz")
    p.add_argument("--out-abc", required=True)
    p.add_argument("--out-glb", default=None)
    p.add_argument("--preview", default=None)
    p.add_argument("--max-morph-elems", type=int, default=20_000_000)
    p.add_argument("--preview-size", type=int, default=512)
    p.add_argument("--camera-json", default=None, help="render the preview from this saved turnaround camera")
    p.add_argument("--camera-view", default="three_quarter")
    a = p.parse_args(script_args())

    reset_scene()
    objs = import_glb(a.input)
    meshes = mesh_objects(objs)
    for arm in [o for o in objs if o.type == "ARMATURE"]:
        bpy.data.objects.remove(arm)
    for o in meshes:
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        o.parent = None
    cache = vcache.load(a.cache)
    verts = vcache.to_zup(cache["verts"], cache["up"]).astype(np.float32)
    T, V, _ = verts.shape
    total = sum(len(o.data.vertices) for o in meshes)
    topology = "matched"
    if total != V:
        topology = "rebuilt"
        meshes = rebuild_mesh_from_cache(cache, verts)
    ensure_materials(meshes)

    offset = 0
    for o in meshes:
        n = len(o.data.vertices)
        inv = np.array(o.matrix_world.inverted(), dtype=np.float64)
        chunk = verts[:, offset:offset + n, :].astype(np.float64)
        chunk = chunk @ inv[:3, :3].T + inv[:3, 3]
        o.data.vertices.foreach_set("co", chunk[0].astype(np.float32).ravel())
        o.shape_key_add(name="Basis", from_mix=False)
        keys = []
        for t in range(T):
            sk = o.shape_key_add(name=f"f{t:05d}", from_mix=False)
            sk.data.foreach_set("co", chunk[t].astype(np.float32).ravel())
            keys.append(sk)
        for t, sk in enumerate(keys):
            f = t + 1
            sk.value = 0.0
            sk.keyframe_insert("value", frame=f - 1)
            sk.value = 1.0
            sk.keyframe_insert("value", frame=f)
            sk.value = 0.0
            sk.keyframe_insert("value", frame=f + 1)
        ad = o.data.shape_keys.animation_data
        if ad and ad.action:
            for fc in iter_fcurves(ad.action):
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"
        offset += n

    scene = bpy.context.scene
    fps = int(round(cache["fps"]))
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = T

    os.makedirs(os.path.dirname(os.path.abspath(a.out_abc)), exist_ok=True)
    abc_kwargs = dict(filepath=a.out_abc, start=1, end=T, selected=False, flatten=True,
                      apply_subdiv=False, export_hair=False, export_particles=False)
    try:
        bpy.ops.wm.alembic_export(**abc_kwargs, evaluation_mode="RENDER")
    except TypeError:
        bpy.ops.wm.alembic_export(**abc_kwargs)
    result = {"ok": True, "abc": a.out_abc, "frames": T, "n_verts": V, "fps": fps, "topology": topology}
    if a.out_glb:
        if T * V * 3 <= a.max_morph_elems:
            export_glb(a.out_glb, animations=True)
            result["glb"] = a.out_glb
        else:
            result["glb_skipped"] = f"morph target payload {T * V * 3} > {a.max_morph_elems}"
    if a.preview:
        setup_world()
        add_lights()
        scene.frame_set(1)
        mn, mx = world_bbox(meshes)
        center = (mn + mx) / 2.0
        if a.camera_json:
            import json
            from _common import build_camera
            params = json.load(open(a.camera_json))["cameras"][a.camera_view]
            build_camera(params)
            setup_render(size=a.preview_size, samples=8)
            r = scene.render
            r.resolution_x, r.resolution_y = params["resolution"]
            r.resolution_percentage = int(round(100 * a.preview_size / max(params["resolution"])))
            render_animation_mp4(a.preview, 1, T, fps, size=None)
        else:
            frames = sorted(set(int(round(x)) for x in np.linspace(1, T, num=min(T, 12))))
            add_camera(center, view_direction("three_quarter"), (mx - mn).length, points=sample_points(meshes, frames),
                       margin=1.25)
            render_animation_mp4(a.preview, 1, T, fps, size=a.preview_size)
        result["preview"] = a.preview
    emit(result)


main()
