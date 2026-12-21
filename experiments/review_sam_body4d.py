"""Reframe raw camera-space MHR geometry for two-view diagnostic playback."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
import bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'animagic/blender'))
from _common import reset_scene,setup_render,setup_world,add_lights,add_camera
case=sys.argv[sys.argv.index('--')+1]
RAW=ROOT/'experiments/out/sam_body4d'/case/'output'
reference_camera='--reference-camera' in sys.argv
OUT=RAW/'reference_camera' if reference_camera else RAW
if '--output-dir' in sys.argv:
 OUT=Path(sys.argv[sys.argv.index('--output-dir')+1]).resolve()
OUT.mkdir(exist_ok=True)
camera_check=json.loads((RAW.parent/'reference-camera-check.json').read_text()) if reference_camera else None
camera_matrix=np.array(camera_check['camera']['matrix_world']) if reference_camera else None
frames=sorted((RAW/'raw/1').glob('*.npz'))
meta=json.loads((RAW.parent/'input.json').read_text());fps=meta['fps'];assert len(frames)==meta['frames']
all_v=[];keys=[]
for f in frames:
 z=np.load(f);v=z['pred_vertices']+z['pred_cam_t'];all_v.append((v*np.array([1,-1,-1]))@camera_matrix[:3,:3].T+camera_matrix[:3,3] if reference_camera else v[:,[0,2,1]]*np.array([1,1,-1]));keys.append(z['pred_keypoints_3d'])
V=np.stack(all_v);K=np.stack(keys);assert np.isfinite(V).all()
F=np.load(RAW/'faces.npy')
reset_scene();setup_world();setup_render(640,8);s=bpy.context.scene;s.render.resolution_y=360;add_lights()
mesh=bpy.data.meshes.new('Native MHR surface');mesh.from_pydata(V[0].tolist(),[],F.tolist());mesh.update();o=bpy.data.objects.new('Recovered human',mesh);s.collection.objects.link(o)
mat=bpy.data.materials.new('Diagnostic clay');mat.diffuse_color=(.12,.32,.55,1);mat.use_nodes=True;bsdf=mat.node_tree.nodes.get('Principled BSDF');bsdf.inputs['Base Color'].default_value=mat.diffuse_color;bsdf.inputs['Roughness'].default_value=.72;mesh.materials.append(mat)
for p in mesh.polygons:p.use_smooth=True
if '--ground-plane' in sys.argv:
 assert not reference_camera,'Diagnostic plane uses raw camera coordinates.'
 ground=json.loads(Path(sys.argv[sys.argv.index('--ground-plane')+1]).read_text())
 n=np.array(ground['camera_normal']);n=n[[0,2,1]]*np.array([1,1,-1])
 bpy.ops.mesh.primitive_plane_add(size=12,location=(-ground['offset']*n).tolist())
 floor=bpy.context.object;floor.name='Inferred support plane - not calibration'
 floor.rotation_mode='QUATERNION';floor.rotation_quaternion=Vector((0,0,1)).rotation_difference(Vector(n.tolist()))
 floor_mat=bpy.data.materials.new('Diagnostic floor');floor_mat.diffuse_color=(.54,.52,.44,1);floor.data.materials.append(floor_mat)
pts=V[:,::30].reshape(-1,3)
if '--framing-case' in sys.argv:
 assert not reference_camera,'Raw camera-space framing only.'
 framing_case=sys.argv[sys.argv.index('--framing-case')+1]
 framing_frames=sorted((ROOT/'experiments/out/sam_body4d'/framing_case/'output/raw/1').glob('*.npz'))
 assert len(framing_frames)==len(frames)
 framing_vertices=[]
 for f in framing_frames:
  z=np.load(f);v=z['pred_vertices']+z['pred_cam_t'];framing_vertices.append(v[::30][:,[0,2,1]]*np.array([1,1,-1]))
 pts=np.stack(framing_vertices).reshape(-1,3)
center=Vector(((pts.min(0)+pts.max(0))/2).tolist());audit=[]
views=[('camera_side',(1,0,0)),('orthogonal',(0,1,0))] if reference_camera else [('camera_side',(0,-1,0)),('orthogonal',(1,0,0))]
for view,direction in views:
 cam=add_camera(center,Vector(direction),float(np.linalg.norm(np.ptp(pts,axis=0))),points=pts,margin=1.12);s.camera=cam
 folder=OUT/view;folder.mkdir(exist_ok=True)
 for i,v in enumerate(V):
  mesh.vertices.foreach_set('co',v.astype(np.float32).ravel());mesh.update();s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
 subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(OUT/f'{view}.mp4')],check=True)
 audit.append(dict(view=view,camera=np.array(cam.matrix_world).tolist(),frames=len(V),fps=fps))
# Body keypoint order follows the shared MHR 70-point convention.
torso=K[:,[5,6]].mean(1)-K[:,[9,10]].mean(1)
tilt=np.degrees(np.arctan2(np.linalg.norm(torso[:,[0,2]],axis=1),-torso[:,1]))
report=dict(views=audit,vertices=int(V.shape[1]),faces=len(F),torso_from_camera_up_degrees=tilt.tolist(),scope='Raw MHR geometry and predicted camera translation; coordinate conversion [x,z,-y] only. Cameras fixed across sequence, independently framed for inspection; no world-up, floor or calibrated-overlay claim.')
if reference_camera:
 world=(torso*np.array([1,-1,-1]))@camera_matrix[:3,:3].T
 report.update(reference_camera=camera_check,torso_from_reference_world_up_degrees=np.degrees(np.arctan2(np.linalg.norm(world[:,:2],axis=1),world[:,2])).tolist(),scope='Same raw predictions transformed with the original source-reference camera. Constant video camera is an assumption, not independently recovered. No pose fitting, floor/contact alignment or target retargeting; independently framed review cameras.')
(OUT/'body-inspection.json').write_text(json.dumps(report,indent=2)+'\n')
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'inspection.blend'))
