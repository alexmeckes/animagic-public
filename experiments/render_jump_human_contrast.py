"""Re-render the same recovered-human geometry/cameras with a visible blue shader."""
from pathlib import Path
import bpy,numpy as np,json,subprocess
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'experiments/out/salvage_sam_jump_turn';O=ROOT/'experiments/out/salvage_sam_jump_opening_cleanup';O.mkdir(exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=str(B/'salvage-jump-turn.blend'));s=bpy.context.scene
for o in s.objects:
 if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers):o.hide_render=True
z=np.load(B/'human.npz');V=z['vertices'].copy();V[:,:,2]-=V[0,:,2].min();F=z['faces'];mesh=bpy.data.meshes.new('Recovered human');mesh.from_pydata(V[0].tolist(),[],F.tolist());mesh.update();obj=bpy.data.objects.new('Recovered human',mesh);s.collection.objects.link(obj)
mat=bpy.data.materials.new('Readable blue human');mat.use_nodes=True;mat.diffuse_color=(.035,.18,.38,1);p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=mat.diffuse_color;p.inputs['Roughness'].default_value=.75;mesh.materials.append(mat)
for poly in mesh.polygons:poly.use_smooth=True
audit=json.loads((B/'render-audit.json').read_text());views=[]
for view in ['side','other']:
 expected=np.array(next(v for v in audit['views'] if v['actor']=='human' and v['view']==view)['camera']);cam=min([o for o in s.objects if o.type=='CAMERA'],key=lambda o:abs(np.array(o.matrix_world)-expected).max());assert abs(np.array(cam.matrix_world)-expected).max()<1e-6;s.camera=cam;folder=O/('human_'+view);folder.mkdir(exist_ok=True)
 for i,v in enumerate(V):
  mesh.vertices.foreach_set('co',v.astype(np.float32).ravel());mesh.update();s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/('human_'+view+'.mp4'))],check=True);views.append(view)
(O/'human-display-review.json').write_text(json.dumps(dict(change='Real Principled BSDF base-color shader, dark blue, roughness .75. Previous material set only viewport diffuse color.',geometry='Identical saved human.npz',camera_matrices_exact=True,frames=len(V),fps=24,views=views,animation_changed=False),indent=2)+'\n')
