"""One default-quality raw ActionMesh inference; retain deforming mesh arrays."""
from pathlib import Path
import time,json,hashlib,os
import numpy as np
import torch
from actionmesh.pipeline import ActionMeshPipeline
from actionmesh.io.video_input import load_frames
from actionmesh.io.mesh_io import save_deformation,save_meshes
ROOT=Path('/workspace/animagic_actionmesh');CASE=ROOT/'cases/dog_jump'
def save(x):(CASE/'run-record.json').write_text(json.dumps(x,indent=2)+'\n')
assert not (CASE/'run-record.json').exists(),'Preserve attempted inference; no silent rerun.'
record=dict(status='loading',seed=44,frames=31,fps=float(os.environ['ANIMAGIC_FPS']),started=time.time(),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,input_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((CASE/'input').glob('*.png'))})
save(record)
try:
    pipeline=ActionMeshPipeline(config_name='actionmesh.yaml',config_dir=str(ROOT/'source/actionmesh/configs'),dtype=torch.bfloat16,lazy_loading=False).to('cuda')
    data=load_frames(str(CASE/'input'),max_frames=31);assert data.n_frames==31
    record.update(status='inference',load_seconds=time.time()-record['started']);save(record);start=time.time()
    with torch.inference_mode():meshes=pipeline(input=data,seed=44)
    out=CASE/'output';out.mkdir(exist_ok=False);save_meshes(meshes,output_dir=str(out));vertices,faces=save_deformation(meshes,path=str(out/'deformations'))
    v=np.load(vertices);f=np.load(faces);assert len(v)==31 and np.isfinite(v).all()
    record.update(status='completed_needs_visual_review',inference_seconds=time.time()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),vertices_shape=list(v.shape),faces_shape=list(f.shape),elapsed_seconds=time.time()-record['started']);save(record)
except Exception as exc:
    record.update(status='failed',error_type=type(exc).__name__,error=str(exc));save(record);raise
