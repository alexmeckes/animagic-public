"""Bake the evaluated vertex positions of an (animated) GLB to a vertex-cache .npz."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402

from _common import bake_vertices, emit, fail, import_glb, make_parser, mesh_objects, reset_scene, script_args, iter_fcurves  # noqa: E402
from animagic import vcache  # noqa: E402


def main() -> None:
    p = make_parser("bake vertices")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--substeps", type=int, default=1)
    a = p.parse_args(script_args())

    reset_scene()
    scene = bpy.context.scene
    if a.fps is not None:
        if a.fps <= 0:
            fail("FPS must be positive")
        scene.render.fps = max(1, round(a.fps))
        scene.render.fps_base = scene.render.fps / a.fps
    if a.input.lower().endswith('.abc'):
        bpy.ops.wm.alembic_import(filepath=os.path.abspath(a.input), set_frame_range=True)
        objs = list(scene.objects)
    else:
        objs = import_glb(a.input)
    has_animation = any(o.animation_data and o.animation_data.action for o in objs)
    has_animation |= any(o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data
                         and o.data.shape_keys.animation_data.action for o in objs)
    has_animation |= any(m.type == 'MESH_SEQUENCE_CACHE' for o in objs for m in o.modifiers)
    actions = [o.animation_data.action for o in objs if o.animation_data and o.animation_data.action]
    actions += [o.data.shape_keys.animation_data.action for o in objs if o.type == 'MESH' and
                o.data.shape_keys and o.data.shape_keys.animation_data and o.data.shape_keys.animation_data.action]
    key_frames = [float(k.co.x) for action in actions for curve in iter_fcurves(action) for k in curve.keyframe_points]
    key_range = [min(key_frames), max(key_frames)] if key_frames else None
    meshes = mesh_objects(objs)
    if not meshes:
        fail("GLB contains no meshes")
    scene = bpy.context.scene
    start = a.start if a.start is not None else scene.frame_start
    end = a.end if a.end is not None else scene.frame_end
    if end < start:
        end = start
    fps = scene.render.fps / scene.render.fps_base
    verts, faces, counts = bake_vertices(meshes, start, end, substeps=a.substeps)
    vcache.save(a.out, verts, faces, fps=fps*a.substeps, up="z", objects=counts,
                extra={'sample_frames': start + __import__('numpy').arange(len(verts))/a.substeps})
    emit({"ok": True, "out": a.out, "frames": int(verts.shape[0]), "n_verts": int(verts.shape[1]),
          "n_faces": int(faces.shape[0]), "fps": fps, "has_animation": bool(has_animation), "key_frame_range": key_range})


main()
