"""Convert OBJ / FBX / glTF / STL / PLY to GLB."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402

from _common import emit, export_glb, fail, make_parser, reset_scene, script_args  # noqa: E402


def main() -> None:
    p = make_parser("convert to glb")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(script_args())
    reset_scene()
    ext = os.path.splitext(a.input)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=a.input)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=a.input)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=a.input)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=a.input)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=a.input)
    else:
        fail(f"unsupported mesh format {ext}")
    if not any(o.type == "MESH" for o in bpy.data.objects):
        fail("no mesh found after import")
    export_glb(a.out, animations=False)
    emit({"ok": True, "out": a.out})


main()
