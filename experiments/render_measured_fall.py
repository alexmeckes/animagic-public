"""Review the actual reimported fall GLB in source and alternate cameras."""
from pathlib import Path
import sys,json
import numpy as np
import bpy
from mathutils import Matrix
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'animagic/blender'))
from _common import reset_scene, import_glb, setup_render, add_lights, build_camera, render_animation_mp4
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/pipeline_measurement_gates/fall'
s=json.loads((OUT/'result.json').read_text());profile=json.loads((OUT/'measurements.json').read_text())
rig=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz')
reset_scene();setup_render(640,16)
scene=bpy.context.scene;scene.render.fps=13;scene.render.fps_base=13/12.8
import_glb(s['candidate_export']['glb']);add_lights()
floor=float(rig.verts_world[:,2].min())
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,floor))
ground=bpy.context.object;ground.name='Diagnostic inferred ground'
mat=bpy.data.materials.new('Ground');mat.diffuse_color=(.72,.74,.78,1);ground.data.materials.append(mat)
cam=json.loads(Path(profile['camera']['path']).read_text())['cameras'][profile['camera_view']]
cam=dict(cam,resolution=[640,360]);obj=build_camera(cam)
render_animation_mp4(str(OUT/'mesh-source-camera.mp4'),1,64,12.8,size=None)
audit=ROOT/'experiments/out/salvage_curve_fall/blender_render_audit.json'
other=json.loads(audit.read_text())['orthogonal_matrix']
obj.matrix_world=Matrix(other);obj.data.lens=33
render_animation_mp4(str(OUT/'mesh-other-camera.mp4'),1,64,12.8,size=None)
(OUT/'render-context.json').write_text(json.dumps(dict(input_glb=s['candidate_export']['glb'],
    source_camera=cam,other_camera_matrix=other,other_lens=33,ground_z=floor,frames=64,fps=12.8,
    note='Reimported GLB; inferred ground for review only. Other view is visualization, not another observation.'),indent=2)+'\n')
