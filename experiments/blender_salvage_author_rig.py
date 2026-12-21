"""Move primary knee/ankle pivots on a separate neutral authoring rig."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'animagic/blender'))
import bpy
from _common import reset_scene,import_glb,export_glb,single_armature,make_parser,script_args
p=make_parser('Authoring leg pivots');p.add_argument('--input',required=True);p.add_argument('--out',required=True);a=p.parse_args(script_args())
reset_scene();import_glb(a.input);arm=single_armature()
bpy.context.view_layer.objects.active=arm;arm.select_set(True);bpy.ops.object.mode_set(mode='EDIT')
changes={}
for side in 'LR':
    thigh,calf,foot=[arm.data.edit_bones[side+'_'+n] for n in ['Thigh','Calf','Foot']]
    knee=calf.head.copy();knee.z=.205
    ankle=foot.head.copy();ankle.z=.095
    changes[side]={'old_knee':list(calf.head),'old_ankle':list(foot.head),'knee':list(knee),'ankle':list(ankle)}
    calf.head=knee;thigh.tail=knee;calf.tail=ankle;foot.head=ankle
bpy.ops.object.mode_set(mode='OBJECT')
export_glb(a.out,animations=False)
Path(a.out).with_suffix('.json').write_text(json.dumps(changes,indent=2)+'\n')
