"""Decimate a GLB's meshes to a vertex budget (keeps UVs/materials; preserves an armature if present)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402

from _common import emit, export_glb, fail, import_glb, make_parser, mesh_objects, reset_scene, script_args  # noqa: E402


def main() -> None:
    p = make_parser("decimate")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-verts", type=int, default=8000)
    a = p.parse_args(script_args())

    reset_scene()
    objs = import_glb(a.input)
    meshes = mesh_objects(objs)
    if not meshes:
        fail("no meshes")
    before = sum(len(o.data.vertices) for o in meshes)
    if before > a.max_verts:
        ratio = a.max_verts / before
        for o in meshes:
            mod = o.modifiers.new("AnimagicDecimate", "DECIMATE")
            mod.ratio = ratio
            mod.use_collapse_triangulate = True
            with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
                bpy.ops.object.modifier_apply(modifier=mod.name)
    after = sum(len(o.data.vertices) for o in meshes)
    export_glb(a.out, animations=False)
    emit({"ok": True, "out": a.out, "verts_before": before, "verts_after": after, "decimated": before > a.max_verts})


main()
