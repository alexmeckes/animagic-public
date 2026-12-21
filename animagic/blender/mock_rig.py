"""Mock auto-rigger: attach a vertical bone chain to any mesh (stand-in for TokenRig)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from _common import (armature_objects, emit, export_glb, fail, import_glb, make_parser,  # noqa: E402
                     mesh_objects, parent_with_weights, reset_scene, script_args, world_bbox)


def main() -> None:
    p = make_parser("mock rig")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bones", type=int, default=4)
    a = p.parse_args(script_args())

    reset_scene()
    objs = import_glb(a.input)
    meshes = mesh_objects(objs)
    if not meshes:
        fail("GLB contains no meshes")
    existing = armature_objects(objs)
    if existing:
        export_glb(a.out, animations=False)
        emit({"ok": True, "out": a.out, "bones": len(existing[0].data.bones), "reused_existing": True})
        return
    mn, mx = world_bbox(meshes)
    c = (mn + mx) / 2.0
    arm_data = bpy.data.armatures.new("Armature")
    arm = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    n = max(1, a.bones)
    prev = None
    for i in range(n):
        b = arm_data.edit_bones.new("root" if i == 0 else f"spine_{i}")
        b.head = Vector((c.x, c.y, mn.z + (mx.z - mn.z) * i / n))
        b.tail = Vector((c.x, c.y, mn.z + (mx.z - mn.z) * (i + 1) / n))
        if prev is not None:
            b.parent = prev
            b.use_connect = True
        prev = b
    bpy.ops.object.mode_set(mode="OBJECT")
    method = parent_with_weights(meshes, arm)
    export_glb(a.out, animations=False)
    emit({"ok": True, "out": a.out, "bones": n, "skin_method": method, "reused_existing": False})


main()
