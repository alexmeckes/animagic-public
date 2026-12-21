"""Save the reimported final diagnostic as an editable Blender action."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'animagic/blender'))
import bpy
from _common import reset_scene,import_glb,emit
root=Path(__file__).resolve().parent/'out/salvage_direct_run';asset=root/'anatomical/run/retained_mesh/animated.glb'
reset_scene();bpy.context.scene.render.fps=60;import_glb(asset)
for action in bpy.data.actions:action.name='Run_Direct_Reference'
scene=bpy.context.scene;scene.frame_start=0;scene.frame_end=83;scene.frame_set(0)
for o in bpy.data.objects:
 if o.type=='ARMATURE':o.show_in_front=True
bpy.ops.file.pack_all();out=root/'Salvage_Direct_Run.blend';bpy.ops.wm.save_as_mainfile(filepath=str(out))
emit({'ok':True,'blend':str(out),'source_glb':str(asset),'action':'Baked editable FK; no live IK control rig','fps':60,'playback_frames':[0,83],'closure_key':84})
