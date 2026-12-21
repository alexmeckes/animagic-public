"""Check the installed CUDA runtime and renderer without learned inference."""
from pathlib import Path
import faulthandler
import json
import sys
import time

ROOT = Path('/workspace/animagic_sam_body4d')
sys.path[:0] = [str(ROOT/'source/scripts'), str(ROOT/'source')]
faulthandler.dump_traceback_later(120, repeat=True)
report = {'started': time.time(), 'stages': [], 'inference_ran': False}


def stage(name):
    report['stages'].append({'name': name, 'elapsed_seconds': time.time()-report['started']})
    (ROOT/'runtime-smoke.json').write_text(json.dumps(report, indent=2)+'\n')
    print(name, flush=True)


stage('starting')
try:
    import torch
    import torchvision
    import numpy as np
    import cv2
    report['versions'] = dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__, opencv=cv2.__version__)
    assert torch.cuda.is_available()
    x=torch.ones((16,16),device='cuda');assert float((x@x).sum())==4096
    torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]],device='cuda'),torch.ones(1,device='cuda'),.5)
    report['gpu'] = torch.cuda.get_device_name(0)
    stage('torchvision_and_cuda_ok')
    import offline_app
    stage('offline_model_import_ok')
    from models.sam3.sam3.model_builder import build_sam3_video_model
    stage('sam3_import_ok')
    import pyrender
    import trimesh
    renderer=pyrender.OffscreenRenderer(64,64)
    scene=pyrender.Scene(ambient_light=[.5,.5,.5])
    scene.add(pyrender.Mesh.from_trimesh(trimesh.creation.icosphere(subdivisions=0)))
    pose=np.eye(4);pose[2,3]=3
    scene.add(pyrender.PerspectiveCamera(yfov=1.),pose=pose)
    color,depth=renderer.render(scene);renderer.delete()
    assert color.shape==(64,64,3) and np.isfinite(depth).all() and (depth>0).any()
    stage('egl_render_ok')
    report['status']='passed'
except Exception as exc:
    report.update(status='failed',error={'type':type(exc).__name__,'message':str(exc)})
    raise
finally:
    faulthandler.cancel_dump_traceback_later()
    report['elapsed_seconds']=time.time()-report['started']
    (ROOT/'runtime-smoke.json').write_text(json.dumps(report,indent=2)+'\n')
