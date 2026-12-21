"""Render neutral turnaround views of a GLB for use as video-model reference images."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402

from _common import (add_camera, add_lights, apply_tracking_material, camera_params, detect_front, sample_points, emit, ensure_materials, fail, import_glb,  # noqa: E402
                     make_parser, mesh_objects, render_still, reset_scene, script_args,
                     setup_render, setup_world, view_direction, world_bbox)


def main() -> None:
    p = make_parser("turnaround render")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--views", default="front,three_quarter,side,back")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--elev", type=float, default=10.0)
    p.add_argument("--front", default="auto", help="auto | +x | -x | +y | -y  (Blender axes; glTF +Z forward is -y)")
    p.add_argument("--tracking-images", action="store_true",
                   help="also render each view with the tracking-friendly material (per-part colours + noise) as <view>_tracking.png")
    a = p.parse_args(script_args())

    reset_scene()
    objs = import_glb(a.input)
    meshes = mesh_objects(objs)
    if not meshes:
        fail("GLB contains no meshes")
    ensure_materials(meshes)
    setup_world()
    setup_render(a.size)
    if a.width and a.height:
        import bpy
        bpy.context.scene.render.resolution_x = a.width
        bpy.context.scene.render.resolution_y = a.height
    add_lights()
    mn, mx = world_bbox(meshes)
    center = (mn + mx) / 2.0
    size = (mx - mn).length  # bbox diagonal: projected extent never exceeds it from any view
    os.makedirs(a.out, exist_ok=True)
    images = {}
    pts = sample_points(meshes, [bpy.context.scene.frame_current])
    from mathutils import Vector
    if a.front == "auto":
        front, confidence = detect_front(pts)
    else:
        front = {"+x": Vector((1, 0, 0)), "-x": Vector((-1, 0, 0)), "+y": Vector((0, 1, 0)), "-y": Vector((0, -1, 0))}[a.front]
        confidence = 1.0
    cameras = {}
    cam_objs = {}
    for view in [v.strip() for v in a.views.split(",") if v.strip()]:
        cam = add_camera(center, view_direction(view, a.elev, front), size, points=pts, square_safe=True)
        path = os.path.join(a.out, f"{view}.png")
        render_still(path)
        images[view] = path
        cameras[view] = camera_params(cam)
        cam_objs[view] = cam
    tracking_images = {}
    tex = None
    if a.tracking_images:
        from _common import armature_objects
        arms = armature_objects(objs)
        tex = apply_tracking_material(meshes, arms[0] if arms else None)
        with open(os.path.join(a.out, "tracking_colours.json"), "w") as fh:
            json.dump(tex["colours"], fh, indent=1)
        for view, cam in cam_objs.items():
            bpy.context.scene.camera = cam
            path = os.path.join(a.out, f"{view}_tracking.png")
            render_still(path)
            tracking_images[view] = path
    for cam in cam_objs.values():
        bpy.data.objects.remove(cam)
    with open(os.path.join(a.out, "cameras.json"), "w") as fh:
        json.dump({"front": list(front), "front_confidence": confidence, "elev_deg": a.elev, "cameras": cameras}, fh, indent=2)
    emit({"ok": True, "images": images, "tracking_images": tracking_images,
          "tracking_colours": os.path.join(a.out, "tracking_colours.json") if tex else None, "texture_info": tex,
          "bbox": {"min": list(mn), "max": list(mx)}, "size": size,
          "front": list(front), "front_confidence": round(confidence, 3), "cameras_json": os.path.join(a.out, "cameras.json")})


main()
