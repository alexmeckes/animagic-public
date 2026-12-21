"""Render frozen dense boar transfer from both sides before skeletal fitting."""
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "animagic/blender")]
from _common import reset_scene, setup_world, setup_render, add_lights

CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "dense"
data = np.load(OUT / "candidate.npz")
v, f = data["vertices"], data["faces"]
reset_scene()
setup_world((.68, .73, .79))
setup_render(720, 12)
scene = bpy.context.scene
scene.render.resolution_y = 600
add_lights()
mesh = bpy.data.meshes.new("Original boar dense transfer")
mesh.from_pydata(v[0].tolist(), [], f.tolist())
mesh.update()
obj = bpy.data.objects.new("Dense transfer diagnostic", mesh)
scene.collection.objects.link(obj)
mat = bpy.data.materials.new("Gold dense transfer")
mat.diffuse_color = (.6, .3, .06, 1)
mat.use_nodes = True
mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.6, .3, .06, 1)
mesh.materials.append(mat)
lo, hi = v.min((0, 1)), v.max((0, 1))
center = Vector(((lo + hi) / 2).tolist())
extent = max(hi - lo)
camera_data = bpy.data.cameras.new("Review camera")
camera_data.type = "ORTHO"
camera_data.ortho_scale = extent * 1.55
camera = bpy.data.objects.new("Review camera", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
for side, direction in {"source": (1, -.45, .48), "opposite": (-1, .45, .48)}.items():
    look = Vector(direction).normalized()
    camera.location = center + look * extent * 4
    camera.rotation_euler = (-look).to_track_quat("-Z", "Y").to_euler()
    folder = OUT / f"render-{side}"
    folder.mkdir(exist_ok=True)
    for frame in range(len(v)):
        mesh.vertices.foreach_set("co", v[frame].astype(np.float32).ravel())
        mesh.update()
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
