"""Editable Blender action, clear pose markers, and a leg-topology checkpoint."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'animagic/blender'))
import bpy
from mathutils import Vector
from _common import reset_scene,import_glb,single_armature,iter_fcurves,setup_world,add_lights,build_camera,setup_render,make_parser,script_args
p=make_parser('Package authored run');p.add_argument('--dir',required=True);a=p.parse_args(script_args());out=Path(a.dir)
reset_scene();scene=bpy.context.scene;scene.render.fps=60;import_glb(out/'animated.glb');arm=single_armature()
scene.frame_start=0;scene.frame_end=47;scene.frame_set(0)
for action in bpy.data.actions:
    action.name='Run_Authored'
    for curve in iter_fcurves(action):
        if not any(m.type=='CYCLES' for m in curve.modifiers):curve.modifiers.new('CYCLES')
for frame,name in [(0,'LEFT CONTACT'),(6,'LEFT COMPRESSION'),(15,'LEFT PUSH'),(18,'FLIGHT'),(24,'RIGHT CONTACT'),(30,'RIGHT COMPRESSION'),(39,'RIGHT PUSH'),(42,'FLIGHT'),(48,'CLOSURE KEY - excluded from playback')]:
    scene.timeline_markers.new(name,frame=frame)
arm.show_in_front=True
for b in arm.data.bones:
    b.hide=('Twist' in b.name or b.name.endswith(('_Forearm','_Hand','_ToeBase')))
arm['authoring']='Explicit foot-path key poses, fixed forward knee plane and body/arm arcs; baked to an editable action.'
arm['frame_contract']='60 fps, 48 playback frames, 0.8 seconds; frame 48 is closure, timeline plays 0-47.'
arm['nominal_model_speed']=.15/(.32*.8)
text=bpy.data.texts.new('AUTHORING_README');text.write('This is an authored run, not recovered video motion.\nThe Run_Authored action is editable FK with cycle modifiers.\nThe authoring script provides analytical two-bone IK and explicit foot trajectories.\nPrimary knee/ankle pivots and lower trouser geometry were rebuilt on this copy.\nBody and source boots remain; trouser cuffs overlap inside boots intentionally.\nFrame 48 closes the action and must not be played as an extra hold.\nSee pose_controls.json and result.json beside this file.\n')
setup_world();add_lights();setup_render(size=768,samples=16)
params=json.loads(Path('experiments/out/salvage_run_pilot/review/front.camera.json').read_text());cam=build_camera(params)
bpy.ops.object.select_all(action='DESELECT');arm.select_set(True);bpy.context.view_layer.objects.active=arm
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            area.spaces.active.region_3d.view_perspective='CAMERA';area.spaces.active.shading.type='MATERIAL'
bpy.ops.wm.save_as_mainfile(filepath=str((out/'Salvage_Authored_Run.blend').resolve()))
# Wireframe is a review-only checkpoint, added after the editable file is saved.
wire=bpy.data.materials.new('Topology wire');wire.diffuse_color=(.02,.65,.28,1)
for obj in bpy.data.objects:
    if obj.type=='MESH' and 'TrouserLeg' in obj.name:
        obj.data.materials.append(wire);m=obj.modifiers.new('Review rings','WIREFRAME');m.thickness=.0007;m.use_replace=False;m.material_offset=len(obj.data.materials)-1
cam.data.type='ORTHO';cam.data.ortho_scale=.55;cam.location=(.48,-.8,.30);target=Vector((0,0,.21));cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
scene.render.resolution_x=768;scene.render.resolution_y=640;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.render.filepath=str((out/'review/leg_topology.png').resolve());bpy.ops.render.render(write_still=True)
