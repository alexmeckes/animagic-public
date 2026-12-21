"""Render both saved SkinTokens boar fits on the original textured mesh.

The scene uses evaluated rig vertices at each native 6 fps frame. It is a
diagnostic of the fitted geometry; the separately exported GLB is checked later.
"""

from pathlib import Path
import json
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "animagic/blender")]
from _common import add_lights, import_glb, mesh_objects, reset_scene, setup_render, setup_world

BOAR = ROOT / "experiments/out/boar_walk"
OUT = BOAR / "actionmesh_mesh_input_ab"
motions = {
    "video_only_fit": np.load(BOAR / "fit/evaluated.npz")["vertices"],
    "native_mesh_input_fit": np.load(OUT / "fit/evaluated.npz")["vertices"],
}
original = np.load(BOAR / "original-mesh.npz")
rest, faces = original["vertices"], original["faces"]
reset_scene()
objects = import_glb(BOAR / "original-boar.glb")
meshes = mesh_objects(objects)
assert len(meshes) == 1 and not any(o.type == "ARMATURE" for o in objects)
obj = meshes[0]
mesh = obj.data
world = np.array([obj.matrix_world @ vertex.co for vertex in mesh.vertices])
assert world.shape == rest.shape and np.linalg.norm(world - rest, axis=1).max() < 1e-6
mesh.calc_loop_triangles()
assert np.array_equal(np.array([face.vertices[:] for face in mesh.loop_triangles]), faces)
obj.matrix_world = Matrix.Identity(4)
assert len(mesh.materials) and mesh.uv_layers.active is not None
setup_world((.78, .81, .85))
setup_render(900, 16)
scene = bpy.context.scene
scene.render.resolution_y = 720
add_lights()
camera_data = bpy.data.cameras.new("A/B review")
camera_data.type = "ORTHO"
camera = bpy.data.objects.new("A/B review", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
source_camera = json.loads((BOAR / "source-camera.json").read_text())
source_matrix = Matrix(source_camera["matrix"])
camera_data.ortho_scale = source_camera["ortho_scale"]
center = Vector(source_camera["center"])
opposite_direction = Vector((-1, .45, .48)).normalized()
for name, motion in motions.items():
    assert motion.shape == (31, len(rest), 3)
    for view in ("source", "opposite"):
        if view == "source":
            camera.matrix_world = source_matrix
        else:
            camera.location = center + opposite_direction * 4
            camera.rotation_euler = (-opposite_direction).to_track_quat("-Z", "Y").to_euler()
        folder = OUT / ("render-" + name + "-" + view)
        folder.mkdir(exist_ok=True)
        for frame in range(31):
            mesh.vertices.foreach_set("co", motion[frame].astype(np.float32).ravel())
            mesh.update()
            scene.render.filepath = str(folder / f"{frame:04d}.png")
            bpy.ops.render.render(write_still=True)

(OUT / "fit-render-provenance.json").write_text(json.dumps({
    "representation": "Both fitted SkinTokens evaluated vertex arrays rendered on the original textured boar mesh; skeleton export checked separately",
    "frames": 31, "fps": 6, "views": ["frozen source camera", "opposite three-quarter"],
    "vertices": len(rest), "faces": len(faces), "texture_materials": len(mesh.materials),
}, indent=2) + "\n")
