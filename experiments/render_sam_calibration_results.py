"""Known camera, fixed per-clip display scale/translation, no pose adjustment."""
from pathlib import Path
import sys,json
import numpy as np
import bpy
from mathutils import Matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'animagic/blender'))
from _common import reset_scene,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/sam_calibration'


def main():
    truth=np.load(OUT/'truth.npz')
    camera=json.loads((OUT/'camera.json').read_text())
    matrix=np.array(camera['matrix_world']);rotation=matrix[:3,:3]
    center=(truth['vertices'].reshape(-1,3).min(0)+truth['vertices'].reshape(-1,3).max(0))/2
    q=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    other=matrix.copy();other[:3,:3]=q@rotation;other[:3,3]=center+q@(matrix[:3,3]-center)
    reset_scene();setup_world();setup_render(size=960,samples=32);add_lights()
    scene=bpy.context.scene;scene.render.resolution_x=960;scene.render.resolution_y=540
    scene.render.film_transparent=True;scene.render.image_settings.color_mode='RGBA'
    bpy.ops.object.camera_add();cam=bpy.context.object
    cam.data.lens=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';scene.camera=cam
    audit=[]
    only=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else None
    for pi,label in enumerate(['standing','reaching','prone']):
        if only and label!=only:continue
        folder=OUT/label/'output'
        frames=[dict(np.load(p)) for p in sorted((folder/'raw/1').glob('*.npz'))]
        vertices=np.stack([z['pred_vertices']+z['pred_cam_t'] for z in frames])
        keypoints=np.stack([z['pred_keypoints_3d']+z['pred_cam_t'] for z in frames])
        vertices=(vertices*[1,-1,-1])@rotation.T
        keypoints=(keypoints*[1,-1,-1])@rotation.T
        gt=truth['positions'][pi]
        length=np.linalg.norm(gt[[13,19]].mean(0)-gt[[1,5]].mean(0))
        pred_length=np.linalg.norm(keypoints[:,[5,6]].mean(1)-keypoints[:,[9,10]].mean(1),axis=-1)
        scale=length/np.median(pred_length)
        offset=gt[[1,5]].mean(0)-scale*keypoints[0,[9,10]].mean(0)
        vertices=vertices*scale+offset
        mesh=bpy.data.meshes.new(label);mesh.from_pydata(vertices[0].tolist(),[],np.load(folder/'faces.npy').tolist());mesh.update()
        obj=bpy.data.objects.new(label,mesh);scene.collection.objects.link(obj)
        mat=bpy.data.materials.new(label+' diagnostic blue');mat.diffuse_color=(.12,.32,.55,1);mat.use_nodes=True
        mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=mat.diffuse_color
        mat.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=.72;mesh.materials.append(mat)
        for polygon in mesh.polygons:polygon.use_smooth=True
        for name,m in [('source',matrix),('orthogonal',other)]:
            cam.matrix_world=Matrix(m.tolist())
            for frame in [0,15]:
                mesh.vertices.foreach_set('co',vertices[frame].astype(np.float32).ravel());mesh.update()
                scene.render.filepath=str(OUT/label/f'recovered-{name}-{frame:02d}.png');bpy.ops.render.render(write_still=True)
        audit.append(dict(pose=label,uniform_display_scale=float(scale),display_translation=offset.tolist(),frames=[0,15],rotation='Exact camera-to-world only; no diagnostic fitted rotation applied.',scope='Scale matches median torso length; one translation matches first-frame hip center. This is a pose comparison, not calibrated metric root placement or a pixel overlay.'))
        bpy.data.objects.remove(obj,do_unlink=True)
    (OUT/(f'result-render-audit-{only}.json' if only else 'result-render-audit.json')).write_text(json.dumps(dict(cameras=[matrix.tolist(),other.tolist()],cases=audit),indent=2)+'\n')


if __name__=='__main__':main()
