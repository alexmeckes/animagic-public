"""Project a rigged GLB's rest-pose vertices through a saved turnaround camera: pixel coordinates + visibility.

Also validates a plain pinhole model (used by the IK solver outside Blender) against Blender's own projection.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

from _common import bake_vertices, build_camera, emit, fail, import_glb, make_parser, mesh_objects, reset_scene, script_args  # noqa: E402
from animagic.camera import PinholeCamera  # noqa: E402
from animagic import vcache  # noqa: E402


def main() -> None:
    p = make_parser("project vertices")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="GLB")
    source.add_argument("--cache", help="posed vertex cache with preserved vertex indices")
    p.add_argument("--cameras", required=True, help="cameras.json written by turnaround.py")
    p.add_argument("--view", default="three_quarter")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", default="1", help="comma list of scene frames to evaluate (animated GLB)")
    a = p.parse_args(script_args())

    reset_scene()
    cache = None
    if a.cache:
        cache = vcache.load(a.cache)
        cache["verts"] = vcache.to_zup(cache["verts"], cache["up"])
        cache_frames = cache.get("frames", np.arange(1, len(cache["verts"]) + 1))
        frame_index = {int(f): i for i, f in enumerate(cache_frames)}
        mesh = bpy.data.meshes.new("ProjectionMesh")
        mesh.from_pydata(cache["verts"][0].tolist(), [], cache["faces"].tolist())
        obj = bpy.data.objects.new("ProjectionMesh", mesh)
        bpy.context.scene.collection.objects.link(obj)
        meshes = [obj]
    else:
        meshes = mesh_objects(import_glb(a.input))
    if not meshes:
        fail("no meshes")
    params = json.load(open(a.cameras))["cameras"][a.view]
    cam = build_camera(params)
    scene = bpy.context.scene
    W, H = params["resolution"]
    pin = PinholeCamera.from_blender(params)
    frames = [int(x) for x in a.frames.split(",") if x.strip()]
    origin = cam.matrix_world.translation
    pixels_all, visible_all, verts_all = [], [], []
    max_dev = 0.0
    for f in frames:
        if cache is not None:
            if f not in frame_index:
                fail(f"frame {f} is missing from the posed vertex cache")
            V = cache["verts"][frame_index[f]].astype(np.float64)
            mesh.vertices.foreach_set("co", V.ravel())
            mesh.update()
            scene.frame_set(f)
            bpy.context.view_layer.update()
        else:
            verts, faces, _ = bake_vertices(meshes, f, f)
            V = verts[0].astype(np.float64)
        uv = np.array([list(world_to_camera_view(scene, cam, Vector(v)))[:2] for v in V])
        px_blender = np.stack([uv[:, 0] * W, (1.0 - uv[:, 1]) * H], axis=1)
        max_dev = max(max_dev, float(np.abs(pin.project(V) - px_blender).max()))
        dg = bpy.context.evaluated_depsgraph_get()
        visible = np.zeros(len(V), dtype=bool)
        for i, v in enumerate(V):
            target = Vector(v)
            d = target - origin
            dist = d.length
            hit, loc, _, _, _, _ = scene.ray_cast(dg, origin, d.normalized(), distance=dist * 10.0)
            visible[i] = (not hit) or ((loc - origin).length >= dist - 1e-3 * dist)
        in_frame = (px_blender[:, 0] >= 0) & (px_blender[:, 0] < W) & (px_blender[:, 1] >= 0) & (px_blender[:, 1] < H)
        pixels_all.append(px_blender.astype(np.float32))
        visible_all.append(visible & in_frame)
        verts_all.append(V.astype(np.float32))
    single = len(frames) == 1
    np.savez_compressed(a.out, pixels=pixels_all[0] if single else np.stack(pixels_all),
                        visible=visible_all[0] if single else np.stack(visible_all),
                        verts_world=verts_all[0] if single else np.stack(verts_all),
                        frames=np.array(frames), resolution=np.array([W, H]), view=np.str_(a.view))
    visible = visible_all[0]
    V = verts_all[0]
    emit({"ok": True, "out": a.out, "n_verts": int(len(V)), "n_visible": int(visible.sum()),
          "pinhole_max_pixel_deviation": max_dev})


if __name__ == "__main__":
    main()
