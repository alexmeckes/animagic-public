"""Visual checks of independent limb challenge poses, unchanged across weights."""
from pathlib import Path
import bpy,numpy as np,json
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_jump';OUT=BASE/'articulated_paws';z=np.load(OUT/'probes.npz');names=list(z['names']);bpy.ops.wm.open_mainfile(filepath=str(OUT/'fit/dog-skintokens-jump.blend'));s=bpy.context.scene;o=next(o for o in s.objects if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers));M=np.array(o.matrix_world.inverted());o.modifiers.clear();center=Vector(json.loads((ROOT/'experiments/out/dog_actionmesh/dense/render-audit.json').read_text())['camera_center']);back=Vector((-1,-.7,.3)).normalized();s.camera.location=center+back*4;s.camera.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler();s.camera.data.ortho_scale=1.08
ids=[i for i,n in enumerate(names) if any(n.startswith(k) for k in ['front_left/bone_11/0/','front_right/bone_15/0/']) and abs(int(n.split('/')[-1]))==90]
for k,i in enumerate(ids):
 for variant in ['baseline','candidate']:
  v=z[variant][i];v=v@M[:3,:3].T+M[:3,3];o.data.vertices.foreach_set('co',v.astype(np.float32).ravel());o.data.update();s.render.filepath=str(OUT/f'probe-{k}-{variant}.png');bpy.ops.render.render(write_still=True)
(OUT/'probe-render-review.json').write_text(json.dumps(dict(indices=ids,names=[names[i] for i in ids],meaning='Independent +/-90-degree front-wrist rotations, beyond fitted70-degree limit; before/after weights with same poses. Preserve broad-probe failure.'),indent=2)+'\n')
