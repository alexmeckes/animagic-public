"""Keep an asset's existing armature and skin weights: strip animations, force rest pose, re-export as GLB."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402

from _common import armature_objects, emit, export_glb, fail, import_glb, make_parser, mesh_objects, reset_scene, script_args  # noqa: E402


def main() -> None:
    p = make_parser("passthrough rig")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(script_args())

    reset_scene()
    objs = import_glb(a.input)
    arms = armature_objects(objs)
    meshes = mesh_objects(objs)
    if not arms:
        fail("input has no armature; run without --keep-rig to auto-rig it")
    if not meshes:
        fail("input has no meshes")
    n_actions = len(bpy.data.actions)
    for o in bpy.data.objects:
        if o.animation_data:
            o.animation_data_clear()
        if o.type == "MESH" and o.data.shape_keys and o.data.shape_keys.animation_data:
            o.data.shape_keys.animation_data_clear()
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)
    for arm in arms:
        arm.data.pose_position = "REST"
        for pb in arm.pose.bones:
            pb.matrix_basis.identity()
        arm.data.pose_position = "POSE"
    skinned = [o for o in meshes if any(m.type == "ARMATURE" for m in o.modifiers)]
    if not skinned:
        fail("meshes are not skinned to the armature")
    export_glb(a.out, animations=False)
    emit({"ok": True, "out": a.out, "bones": len(arms[0].data.bones), "meshes": len(meshes), "skinned_meshes": len(skinned),
          "stripped_actions": n_actions})


main()
