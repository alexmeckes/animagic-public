"""Build a synthetic four-legged test creature with a proper skeleton, exported as GLB."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from _common import (emit, ensure_materials, export_glb, make_parser, parent_with_weights,  # noqa: E402
                     reset_scene, script_args)


def add_sphere(loc, scale, r):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=32, ring_count=16)
    o = bpy.context.active_object
    o.scale = scale
    return o


def add_cyl(loc, r, depth):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, location=loc, vertices=24)
    return bpy.context.active_object


def main() -> None:
    p = make_parser("make test character")
    p.add_argument("--out", required=True)
    p.add_argument("--faces", type=int, default=6000)
    p.add_argument("--skin", default="auto", choices=["auto", "nearest"])
    a = p.parse_args(script_args())

    reset_scene()
    parts = [add_sphere((0, 0, 1.0), (0.7, 1.1, 0.6), 0.6), add_sphere((0, -1.0, 1.35), (1, 1, 1), 0.32)]
    legs = [(-0.35, -0.55), (0.35, -0.55), (-0.35, 0.55), (0.35, 0.55)]
    for x, y in legs:
        parts.append(add_cyl((x, y, 0.5), 0.11, 0.98))
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    with bpy.context.temp_override(active_object=parts[0], selected_objects=parts,
                                   selected_editable_objects=parts):
        bpy.ops.object.join()
    body = bpy.context.active_object
    body.name = "Creature"
    body.data.name = "Creature"
    with bpy.context.temp_override(object=body, active_object=body, selected_objects=[body]):
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        try:
            body.data.remesh_voxel_size = 0.05
            body.data.remesh_voxel_adaptivity = 0.0
            bpy.ops.object.voxel_remesh()
        except Exception as exc:  # noqa: BLE001
            print(f"[animagic] voxel remesh skipped: {exc}")
        n_poly = len(body.data.polygons)
        if n_poly > a.faces:
            mod = body.modifiers.new("Dec", "DECIMATE")
            mod.ratio = a.faces / n_poly
            bpy.ops.object.modifier_apply(modifier=mod.name)
    body.data.polygons.foreach_set("use_smooth", [True] * len(body.data.polygons))
    ensure_materials([body], rgb=(0.20, 0.55, 0.60))

    arm_data = bpy.data.armatures.new("Armature")
    arm = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    spec = [
        ("root", (0, 0.35, 1.0), (0, 0.0, 1.0), None),
        ("spine", (0, 0.0, 1.0), (0, -0.5, 1.05), "root"),
        ("neck", (0, -0.5, 1.05), (0, -0.8, 1.25), "spine"),
        ("head", (0, -0.8, 1.25), (0, -1.25, 1.4), "neck"),
    ]
    for tag, (x, y) in zip(["FL", "FR", "BL", "BR"], legs):
        parent = "spine" if y < 0 else "root"
        spec.append((f"leg_{tag}_upper", (x, y, 0.95), (x, y, 0.5), parent))
        spec.append((f"leg_{tag}_lower", (x, y, 0.5), (x, y, 0.03), f"leg_{tag}_upper"))
    eb = {}
    for name, head, tail, parent in spec:
        b = arm_data.edit_bones.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent:
            b.parent = eb[parent]
        eb[name] = b
    bpy.ops.object.mode_set(mode="OBJECT")

    if a.skin == "auto":
        method = parent_with_weights([body], arm)
    else:
        from _common import skin_by_nearest_bones
        skin_by_nearest_bones(body, arm)
        method = "nearest"
    export_glb(a.out, animations=False)
    emit({"ok": True, "out": a.out, "verts": len(body.data.vertices), "faces": len(body.data.polygons),
          "bones": len(arm_data.bones), "skin_method": method})


main()
