"""Reimport the exported GLB, check skin playback, and render its real skeleton."""
from pathlib import Path
import json
import os
import struct
import sys

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from mathutils.kdtree import KDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "animagic/blender")]
from _common import reset_scene, import_glb, mesh_objects, setup_world, setup_render, add_lights

CASE = ROOT / "experiments/out/boar_walk"
FIT = os.environ.get("ANIMAGIC_BOAR_FIT", "fit")
STEM = os.environ.get("ANIMAGIC_BOAR_STEM", "boar-walk-rigged")
OUT = CASE / ("delivery" if FIT == "fit" else "cycle/delivery")
OUT.mkdir(exist_ok=True)
reference = np.load(CASE / FIT / "reference120.npy")
reset_scene()
scene = bpy.context.scene
scene.render.fps = 60  # Import converts glTF seconds to the scene's frame rate.
objects = import_glb(CASE / f"{STEM}.glb")
arm = next(obj for obj in objects if obj.type == "ARMATURE")
meshes = mesh_objects(objects)
assert len(meshes) == 1
mesh = meshes[0]
assert mesh.data.shape_keys is None and any(mod.type == "ARMATURE" for mod in mesh.modifiers)
assert len(mesh.data.materials) >= 1
blob = (CASE / f"{STEM}.glb").read_bytes()
meta_size = struct.unpack_from("<I", blob, 12)[0]
meta = json.loads(blob[20:20 + meta_size])
assert len(meta["skins"]) == 1 and len(meta["animations"]) == 1
assert len(meta["skins"][0]["joints"]) == 28
assert not any("targets" in primitive for model in meta["meshes"] for primitive in model["primitives"])
animated_nodes = {channel["target"]["node"] for channel in meta["animations"][0]["channels"]}
assert len(animated_nodes.intersection(meta["skins"][0]["joints"])) >= 20


def coordinates():
    evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    temporary = evaluated.to_mesh()
    vertices = np.array([evaluated.matrix_world @ v.co for v in temporary.vertices])
    evaluated.to_mesh_clear()
    return vertices


scene.frame_set(0)
tree = KDTree(len(reference[0]))
for i, point in enumerate(reference[0]):
    tree.insert(point, i)
tree.balance()
reorder = np.array([tree.find(v)[1] for v in coordinates()])
errors = []
for sample in range(len(reference)):
    scene.frame_set(sample // 2, subframe=(sample % 2) / 2)
    errors.append(float(np.linalg.norm(coordinates() - reference[sample, reorder], axis=1).max()))
roundtrip = {
    "passed": max(errors) < 1e-4, "sample_fps": 120, "samples": len(errors),
    "max_vertex_error": max(errors), "bones": 28, "skins": 1,
    "animated_joint_nodes": len(animated_nodes.intersection(meta["skins"][0]["joints"])),
    "animations": 1, "morphs": 0, "duration_seconds": (len(reference) - 1) / 120,
    "textured_materials": len(mesh.data.materials),
    "meaning": "Actual exported GLB reimported and sampled at keys and between keys; contacts and loop remain separate checks",
}
(OUT / "roundtrip.json").write_text(json.dumps(roundtrip, indent=2) + "\n")
assert roundtrip["passed"], roundtrip

setup_world((.70, .75, .82))
setup_render(900, 12)
scene.render.resolution_y = 720
add_lights()
extents = reference.max((0, 1)) - reference.min((0, 1))
center = Vector(((reference.min((0, 1)) + reference.max((0, 1))) / 2).tolist())
extent = float(max(extents))
camera_data = bpy.data.cameras.new("Export review")
camera_data.type = "ORTHO"
camera_data.ortho_scale = extent * 1.55
camera = bpy.data.objects.new("Export review", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
projections = {}
for name, direction in {"source": (1, -.45, .48), "opposite": (-1, .45, .48)}.items():
    look = Vector(direction).normalized()
    camera.location = center + look * extent * 4
    camera.rotation_euler = (-look).to_track_quat("-Z", "Y").to_euler()
    folder = OUT / f"render-{name}"
    folder.mkdir(exist_ok=True)
    projections[name] = []
    for frame in range(round((len(reference) - 1) / 120 * 6) + 1):
        scene.frame_set(frame * 10)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
        links = []
        for bone in arm.pose.bones:
            if bone.parent is None:
                continue
            pair = []
            for point in (bone.parent.head, bone.head):
                projected = world_to_camera_view(scene, camera, arm.matrix_world @ point)
                pair.append([float(projected.x) * 900, (1 - float(projected.y)) * 720])
            links.append(pair)
        projections[name].append(links)
(OUT / "skeleton-projections.json").write_text(json.dumps(projections) + "\n")
print(json.dumps(roundtrip, indent=2))
