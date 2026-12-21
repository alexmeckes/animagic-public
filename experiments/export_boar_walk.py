"""Export the fitted boar walk as the actual textured SkinTokens bone animation."""
from pathlib import Path
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "animagic/blender")]
from _common import reset_scene, import_glb, mesh_objects
from animagic.rig import load_rig

CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / os.environ.get("ANIMAGIC_BOAR_FIT", "fit")
STEM = os.environ.get("ANIMAGIC_BOAR_STEM", "boar-walk-rigged")
rig = load_rig(CASE / "skintokens/rig-data.npz")
motion = np.load(OUT / "motion.npz")
expected = np.load(OUT / "evaluated.npz")["vertices"]
reset_scene()
objects = import_glb(CASE / "skintokens/raw_transfer.glb")
arm = next(obj for obj in objects if obj.type == "ARMATURE")
meshes = mesh_objects(objects)
assert len(meshes) == 1
mesh = meshes[0]
assert mesh.data.shape_keys is None
assert any(mod.type == "ARMATURE" for mod in mesh.modifiers)
arm.animation_data_clear()
arm.show_in_front = True
arm.data.display_type = "OCTAHEDRAL"
scene = bpy.context.scene
scene.render.fps = 6
rest = [np.array(arm.data.bones[name].matrix_local) for name in rig.bone_names]
for bone in arm.pose.bones:
    bone.rotation_mode = "QUATERNION"
last = {}


def coordinates():
    evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    temporary = evaluated.to_mesh()
    vertices = np.array([evaluated.matrix_world @ vert.co for vert in temporary.vertices])
    evaluated.to_mesh_clear()
    return vertices


actual = []
native_count = len(motion["R"])
for frame in range(native_count):
    scene.frame_set(frame + 1)
    for j, name in enumerate(rig.bone_names):
        transform = np.eye(4)
        transform[:3, :3] = motion["R"][frame, j] @ rest[j][:3, :3]
        transform[:3, 3] = motion["position"][frame, j]
        arm.pose.bones[name].matrix = Matrix(transform.tolist())
        bpy.context.view_layer.update()
    for name in rig.bone_names:
        bone = arm.pose.bones[name]
        if name in last and bone.rotation_quaternion.dot(last[name]) < 0:
            bone.rotation_quaternion.negate()
        last[name] = bone.rotation_quaternion.copy()
        for channel in ("location", "rotation_quaternion", "scale"):
            bone.keyframe_insert(channel, frame=frame + 1, group=name)
    actual.append(coordinates())
native_error = float(np.linalg.norm(np.array(actual) - expected, axis=-1).max())
assert native_error < 1e-5, native_error

arm.animation_data.action.name = os.environ.get("ANIMAGIC_BOAR_ACTION", "Boar_Walk_Recovered_5s")
for layer in arm.animation_data.action.layers:
    for strip in layer.strips:
        for bag in strip.channelbags:
            for curve in bag.fcurves:
                for key in curve.keyframe_points:
                    key.interpolation = "LINEAR"
                    key.co.x = 1 + (key.co.x - 1) * 10
                curve.update()
scene.render.fps = 60
duration = (native_count - 1) / 6
export_count = round(duration * 60) + 1
scene.frame_start, scene.frame_end = 1, export_count
reference = []
for frame in range(export_count):
    scene.frame_set(frame + 1)
    reference.append(coordinates())
np.save(OUT / "reference60.npy", np.array(reference, np.float32))
reference120 = []
for sample in range(round(duration * 120) + 1):
    value = 1 + sample / 2
    scene.frame_set(int(value), subframe=value - int(value))
    reference120.append(coordinates())
np.save(OUT / "reference120.npy", np.array(reference120, np.float32))
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(CASE / f"{STEM}.blend"))
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
mesh.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(
    filepath=str(CASE / f"{STEM}.glb"), export_format="GLB", use_selection=True,
    export_animations=True, export_skins=True, export_morph=False,
    export_frame_range=True, export_force_sampling=True,
    export_anim_slide_to_zero=True, export_all_influences=True,
    export_optimize_animation_size=False,
)
(OUT / "export.json").write_text(json.dumps({
    "representation": "Original textured boar driven by 28 generated SkinTokens bones; no morph animation",
    "native_skin_vs_fit_max_error": native_error, "native_fps": 6,
    "export_fps": 60, "duration_seconds": duration, "bones": rig.n_bones,
    "morphs": 0, "loop_status": "Source-aligned one-shot" if OUT.name == "fit" else "Derived periodic cycle; contact still under review",
}, indent=2) + "\n")
print("Bone animation exported; native parity max", native_error)
