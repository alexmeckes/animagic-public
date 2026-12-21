"""Retrieve completed GLB frames after quota failure, without model resampling."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,trimesh
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend,AgentError
from experiments.dispatch_dog_jump import retry_read
OUT=ROOT/'experiments/out/dog_actionmesh_jump';folder=OUT/'output';folder.mkdir(exist_ok=True)
b=RunPodBackend(Settings())
try:
 b.up(wait_setup=False);c=b.client(ensure_setup=False);assert not any(j.get('status')=='running' for j in retry_read(c.jobs))
 inventory=retry_read(lambda:c.exec('ls -lh /workspace/animagic_actionmesh/cases/dog_jump/output',timeout=30));(OUT/'recovery-inventory.txt').write_text(inventory['stdout']);assert inventory['rc']==0
 for i in range(31):
  p=folder/f'mesh_{i:02d}.glb'
  if not p.exists():
   for attempt in range(8):
    try:
     retry_read(lambda:c.get('/workspace/animagic_actionmesh/cases/dog_jump/output/'+p.name,p));break
    except AgentError:
     if attempt==7:raise
     time.sleep(3)
  print('Retrieved',i,flush=True)
finally:
 b.stop();(OUT/'gpu-stop.json').write_text(json.dumps(dict(status=b.find_pod()['desiredStatus'],time=time.time()),indent=2))
meshes=[trimesh.load(p,force='mesh',process=False) for p in sorted(folder.glob('mesh_*.glb'))]
assert len(meshes)==31 and all(np.array_equal(m.faces,meshes[0].faces) for m in meshes)
v=np.stack([m.vertices.astype(np.float32) for m in meshes])[:,:,[2,0,1]];v[:,:,0]*=-1;assert np.isfinite(v).all()
np.save(folder/'deformations_vertices.npy',v);np.save(folder/'deformations_faces.npy',meshes[0].faces.astype(np.int32))
(OUT/'output-recovery.json').write_text(json.dumps(dict(status='recovered_completed_mesh_frames',reason='Remote quota failure during redundant array save after all31 GLBs saved',model_reruns=0,coordinate_conversion='Exact upstream save_deformation: (-Z,X,Y)',vertices_shape=list(v.shape),faces_shape=list(meshes[0].faces.shape),topology_identical=True,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}),indent=2)+'\n')
print(v.shape,flush=True)
