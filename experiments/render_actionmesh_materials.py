from pathlib import Path
import json,sys
import numpy as np,bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_actionmesh_materials';RAW=ROOT/'experiments/out/raccoon_actionmesh'
bpy.ops.wm.open_mainfile(filepath=str(OUT/'raccoon-actionmesh-textured.blend'));s=bpy.context.scene;o=next(x for x in s.objects if x.type=='MESH');v=np.load(RAW/'output/deformations_vertices.npy');errors=[]
for i in range(31):
 data=np.empty(v.shape[1]*3,dtype=np.float32);o.data.shape_keys.key_blocks[f'Frame_{i:02d}'].data.foreach_get('co',data);errors.append(float(abs(data.reshape(-1,3)-v[i]).max()))
assert max(errors)==0
lo=v.min((0,1));hi=v.max((0,1));center=Vector(((lo+hi)/2).tolist());extent=float(np.max(hi-lo));cam=s.camera;cam.data.ortho_scale=extent*1.45
for view,back in [('x',(1,0,.18)),('minus_x',(-1,0,.18))]:
 back=Vector(back).normalized();cam.location=center+back*extent*4;cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler();folder=OUT/f'render-{view}';folder.mkdir(exist_ok=False)
 for i in range(31):s.frame_set(i+1);s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
(OUT/'motion-preservation.json').write_text(json.dumps(dict(frames=31,max_shape_key_coordinate_change=max(errors),method='Every stored morph coordinate compared to frozen raw ActionMesh array',source=str(RAW/'output/deformations_vertices.npy')),indent=2)+'\n')
