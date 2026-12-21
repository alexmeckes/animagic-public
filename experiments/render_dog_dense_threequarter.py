"""Camera-only review of the saved dense dog animation; no motion changes."""
from pathlib import Path
import bpy,json,hashlib
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1]
DENSE=ROOT/'experiments/out/dog_actionmesh/dense'
OUT=DENSE/'threequarter';OUT.mkdir(exist_ok=True)
source=DENSE/'dog-dense-transfer.blend'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before=sha(source)
bpy.ops.wm.open_mainfile(filepath=str(source))
s=bpy.context.scene
info=json.loads((DENSE/'render-audit.json').read_text())
center=Vector(info['camera_center']);back=Vector((1,-.7,.30)).normalized()
cam=s.camera
assert cam and cam.type=='CAMERA'
cam.location=center+back*4
cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler()
cam.data.type='ORTHO';cam.data.ortho_scale=1.03
s.render.resolution_x=960;s.render.resolution_y=800;s.render.resolution_percentage=100
s.render.fps=8
for i in range(31):
 s.frame_set(i+1)
 s.render.filepath=str(OUT/f'{i:04d}.png')
 bpy.ops.render.render(write_still=True)
assert sha(source)==before
(OUT/'camera-review.json').write_text(json.dumps(dict(source_blend_sha256=before,candidate_sha256=sha(DENSE/'candidate.npz'),frames=31,fps=8,camera_back=list(back),camera_center=list(center),ortho_scale=cam.data.ortho_scale,change='Camera and render resolution only; saved animation asset unchanged',limits='Repeated preview is not a qualified loop; no new motion or contact checks'),indent=2)+'\n')
