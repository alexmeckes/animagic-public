"""Diagnostic render: blue outer skin, red inner lining, orange background."""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'animagic/blender'))
import bpy
from _common import import_glb, reset_scene, build_camera, add_lights, setup_render
from mathutils import Vector

out=Path(sys.argv[sys.argv.index('--')+1])
reset_scene();bpy.context.scene.render.fps=72;bpy.context.scene.render.fps_base=1
import_glb(str(out/'animated.glb'))
for material in bpy.data.materials:
    if not material.use_nodes:continue
    bsdf=material.node_tree.nodes.get('Principled BSDF')
    if bsdf is None:bsdf=material.node_tree.nodes.new('ShaderNodeBsdfPrincipled')
    for link in list(material.node_tree.links):material.node_tree.links.remove(link)
    bsdf.inputs['Base Color'].default_value=(.8,.02,.01,1) if material.name.startswith('CuffInterior') else (.01,.1,.8,1)
    bsdf.inputs['Roughness'].default_value=1
    material.node_tree.links.new(bsdf.outputs['BSDF'], material.node_tree.nodes.get('Material Output').inputs['Surface'])
world=bpy.data.worlds.new('DiagnosticOrange');world.use_nodes=True
world.node_tree.nodes.get('Background').inputs['Color'].default_value=(1,.25,.01,1)
bpy.context.scene.world=world
build_camera(json.loads((out/'review/cuff.camera.json').read_text()));add_lights();setup_render(size=768,samples=16)
scene=bpy.context.scene;scene.render.resolution_x=768;scene.render.resolution_y=432
scene.render.fps=72;scene.render.fps_base=1;scene.frame_set(10)
scene.render.image_settings.file_format='PNG';scene.render.filepath=str((out/'review/cuff_diagnostic.png').resolve())
bpy.ops.render.render(write_still=True)
camera=scene.camera;corners=camera.data.view_frame(scene=scene)
hits=[]
for x,y in [(298,158),(300,160),(302,162),(306,170),(294,165)]:
    local=corners[3]+(corners[0]-corners[3])*(x/512)+(corners[2]-corners[3])*(y/288)
    direction=camera.matrix_world.to_3x3()@local.normalized()
    hit,location,normal,index,obj,matrix=scene.ray_cast(bpy.context.evaluated_depsgraph_get(),camera.matrix_world.translation,direction)
    hits.append({'pixel':[x,y],'hit':hit,'material':obj.data.materials[obj.data.polygons[index].material_index].name if hit else None,'face':index})
print('RAY_HITS',json.dumps(hits))
mesh_obj=next(o for o in scene.objects if o.type=='MESH' and len(o.data.polygons)>100)
for index in [3738,3739,7902]:
    poly=mesh_obj.data.polygons[index]
    print('REST_FACE',index,[(mesh_obj.matrix_world@mesh_obj.data.vertices[i].co)[:] for i in poly.vertices])
