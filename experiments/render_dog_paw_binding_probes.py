"""Visual checks of independent limb challenge poses, unchanged across weights."""
from pathlib import Path
import bpy,numpy as np,json
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh/skintokens';OUT=BASE/'paw_binding';z=np.load(OUT/'probes.npz');names=list(z['names']);bpy.ops.wm.open_mainfile(filepath=str(OUT/'refit/dog-skintokens-trot.blend'));s=bpy.context.scene;o=next(o for o in s.objects if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers));M=np.array(o.matrix_world.inverted());o.modifiers.clear();center=Vector(json.loads((ROOT/'experiments/out/dog_actionmesh/dense/render-audit.json').read_text())['camera_center']);back=Vector((-1,-.7,.3)).normalized();s.camera.location=center+back*4;s.camera.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler();s.camera.data.ortho_scale=1.08
ids=[i for i,n in enumerate(names) if n.startswith('hind_right/') and '/0/' in n][:2]+[i for i,n in enumerate(names) if n.startswith('front_right/') and '/0/' in n][-2:]
for k,i in enumerate(ids):
 for variant in ['baseline','candidate']:
  v=z[variant][i];v=v@M[:3,:3].T+M[:3,3];o.data.vertices.foreach_set('co',v.astype(np.float32).ravel());o.data.update();s.render.filepath=str(OUT/f'probe-{k}-{variant}.png');bpy.ops.render.render(write_still=True)
(OUT/'probe-render-review.json').write_text(json.dumps(dict(indices=ids,names=[names[i] for i in ids],meaning='Independent +/-30-degree hind-root and front-paw rotations, no trot fitting; before/after weights with exact same poses.'),indent=2)+'\n')
