"""Ground-truth generator: render an asset's own animation clip from a saved turnaround camera and export the
true per-frame bone rotations and vertex positions, so a motion-recovery method can be scored exactly."""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

from _common import (add_lights, apply_tracking_material, armature_objects, bake_vertices, bones_dfs, build_camera, emit, ensure_materials, fail,  # noqa: E402
                     import_glb, iter_fcurves, make_parser, mesh_objects, reset_scene, script_args, setup_render,
                     setup_world)
from animagic import vcache  # noqa: E402


def main() -> None:
    p = make_parser("render ground-truth animation")
    p.add_argument("--input", required=True, help="GLB that still contains its animations")
    p.add_argument("--action", required=True, help="animation name, e.g. Walk")
    p.add_argument("--cameras", required=True)
    p.add_argument("--view", default="three_quarter")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--texture", default="none", help="none | tracking | tracking_cells | tracking_unlit (per-part colours + pattern)")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed of the clip (0.5 = slow motion)")
    p.add_argument("--zoom", type=float, default=1.0, help="focal-length factor (<1 = character smaller in frame, like a generated clip)")
    a = p.parse_args(script_args())

    reset_scene()
    objs = import_glb(a.input)
    arms = armature_objects(objs)
    meshes = mesh_objects(objs)
    if not arms or not meshes:
        fail("need a rigged, animated GLB")
    arm = arms[0]
    action = next((act for act in bpy.data.actions if a.action.lower() in act.name.lower()), None)
    if action is None:
        fail(f"no action matching {a.action}; have {[x.name for x in bpy.data.actions]}")
    if not arm.animation_data:
        arm.animation_data_create()
    arm.animation_data.action = action
    try:  # slotted actions (Blender >= 4.4)
        if getattr(action, "slots", None) and len(action.slots):
            arm.animation_data.action_slot = action.slots[0]
    except Exception:  # noqa: BLE001
        pass
    for fc in iter_fcurves(action):
        if not any(m.type == "CYCLES" for m in fc.modifiers):
            fc.modifiers.new("CYCLES")
    scene = bpy.context.scene
    scene.render.fps = a.fps
    scene.render.fps_base = 1.0
    T = int(round(a.seconds * a.fps))
    scene.frame_start, scene.frame_end = 1, T
    speed_applied = 1.0
    if abs(a.speed - 1.0) > 1e-6:  # Blender time stretching: the clip plays at `speed` x its authored rate
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = int(round(100 / a.speed))
        speed_applied = 100 / scene.render.frame_map_new

    params = json.load(open(a.cameras))["cameras"][a.view]
    if abs(a.zoom - 1.0) > 1e-6:
        params = {**params, "lens_mm": params["lens_mm"] * a.zoom}
    cam = build_camera(params)
    tex = apply_tracking_material(meshes, arm, style=a.texture.split("_", 1)[1] if "_" in a.texture else "noise") if a.texture.startswith("tracking") else None
    if tex is None:
        ensure_materials(meshes)
    setup_world()
    setup_render(size=1024, samples=16)
    scene.render.resolution_x, scene.render.resolution_y = params["resolution"]
    scene.camera = cam
    add_lights()
    os.makedirs(a.out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="animagic_gt_")
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = os.path.join(tmp, "f_")
    bpy.ops.render.render(animation=True)
    video = os.path.join(a.out_dir, "gt_video.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(a.fps), "-start_number", "1", "-i",
                    os.path.join(tmp, "f_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", video], check=True)

    # ground truth: world-space delta rotation of every bone vs rest, root position, and vertex positions
    bones = bones_dfs(arm)
    names = [b.name for b in bones]
    R = np.zeros((T, len(bones), 3, 3))
    pos = np.zeros((T, len(bones), 3))
    for f in range(1, T + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        for i, b in enumerate(bones):
            pb = arm.pose.bones[b.name]
            delta = (pb.matrix @ b.matrix_local.inverted()).to_3x3()
            R[f - 1, i] = np.array(delta)
            pos[f - 1, i] = np.array(pb.head)
    verts, faces, counts = bake_vertices(meshes, 1, T)
    vcache.save(os.path.join(a.out_dir, "gt_verts.npz"), verts, faces, fps=a.fps, up="z", objects=counts)
    np.savez_compressed(os.path.join(a.out_dir, "gt_rotations.npz"), R=R, head_pos=pos, bone_names=np.str_(json.dumps(names)),
                        fps=np.float64(a.fps), arm_world=np.array(arm.matrix_world))
    emit({"ok": True, "video": video, "frames": T, "fps": a.fps, "action": action.name, "bones": len(bones),
          "texture": a.texture, "texture_info": tex, "speed": speed_applied, "zoom": a.zoom, "camera": params,
          "gt_verts": os.path.join(a.out_dir, "gt_verts.npz"), "gt_rotations": os.path.join(a.out_dir, "gt_rotations.npz")})


main()
