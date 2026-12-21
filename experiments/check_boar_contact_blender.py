"""Reimport and sample the isolated boar contact-follow-up skeletal GLB."""
from pathlib import Path
import hashlib
import json
import struct
import sys

import bpy
import numpy as np
from mathutils.kdtree import KDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "animagic/blender")]
from _common import reset_scene, import_glb, mesh_objects

CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "contact-fit-followup"
GLB = CASE / "boar-walk-contact-followup.glb"
reference = np.load(OUT / "reference120.npy")
reset_scene()
scene = bpy.context.scene
scene.render.fps = 60
objects = import_glb(GLB)
arm = next(o for o in objects if o.type == "ARMATURE")
mesh = mesh_objects(objects)[0]
assert mesh.data.shape_keys is None and any(m.type == "ARMATURE" for m in mesh.modifiers)
blob = GLB.read_bytes()
meta_size = struct.unpack_from("<I", blob, 12)[0]
meta = json.loads(blob[20:20 + meta_size])
assert len(meta["skins"]) == 1 and len(meta["skins"][0]["joints"]) == 28
assert not any("targets" in p for m in meta["meshes"] for p in m["primitives"])


def coords():
    evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    temporary = evaluated.to_mesh()
    world = np.array([evaluated.matrix_world @ v.co for v in temporary.vertices])
    evaluated.to_mesh_clear()
    return world


scene.frame_set(0)
tree = KDTree(len(reference[0]))
for i, point in enumerate(reference[0]):
    tree.insert(point, i)
tree.balance()
order = np.array([tree.find(v)[1] for v in coords()])
errors = []
for sample in range(len(reference)):
    scene.frame_set(sample // 2, subframe=(sample % 2) / 2)
    errors.append(float(np.linalg.norm(coords() - reference[sample, order], axis=1).max()))
report = {
    "blender": bpy.app.version_string,
    "samples": len(reference), "fps": 120,
    "max_vertex_error": max(errors), "passed": bool(max(errors) < 1e-4),
    "bones": len(meta["skins"][0]["joints"]), "skins": len(meta["skins"]), "morphs": 0,
    "glb_sha256": hashlib.sha256(blob).hexdigest(),
    "limits": "Export/interpolation parity; source, contact and visual quality evaluated separately",
}
(OUT / "roundtrip.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
assert report["passed"]
