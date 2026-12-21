"""Re-export an already baked .blend without repeating rendering or inference."""
from pathlib import Path
import sys,bpy
args=sys.argv[sys.argv.index('--')+1:];blend,out=args
bpy.ops.wm.open_mainfile(filepath=str(Path(blend).resolve()));bpy.ops.object.select_all(action='DESELECT');arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE');arm.select_set(True)
for o in bpy.context.scene.objects:
 if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers):o.select_set(True)
bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(Path(out).resolve()),export_format='GLB',use_selection=True,export_animations=True,export_skins=True,export_animation_mode='ACTIONS',export_anim_slide_to_zero=True,export_all_influences=True,export_frame_range=False,export_force_sampling=True)
