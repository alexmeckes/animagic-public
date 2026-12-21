"""Freeze the four-step decoder-seed experiment and verify refiner parity."""
from pathlib import Path
import sys,json,hashlib,shutil,tarfile,time
import numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from experiments.motion_seed_surface_tracking import MotionSeedTracker
P=R/'experiments/out/dog_turn_hop_motion_seed';B=R/'experiments/out/dog_actionmesh_turn_hop';S=R/'experiments/out/dog_turn_hop_latent_shapes';Q=R/'experiments/out/dog_turn_hop_sequential';C=R/'experiments/out/dog_turn_hop_constrained'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 P.mkdir(exist_ok=False);(P/'input').mkdir();(P/'experiments').mkdir()
 for n,p in [('baseline',B/'output'),('spatial',S),('sequential',Q),('source_frames',B/'input'),('source.mp4',B/'source.mp4')]:
  (P/n).symlink_to(p,target_is_directory=p.is_dir())
 raw=np.load(B/'output/deformations_vertices.npy');faces=np.load(B/'output/deformations_faces.npy')
 np.save(P/'input/rest.npy',raw[0]);np.save(P/'input/start.npy',raw[15]);np.save(P/'input/faces.npy',faces)
 a=np.load(C/'replay/windows/02-anchor.npz');v=np.load(C/'replay/windows/02-raw.npz')
 np.savez(P/'input/replay-control.npz',anchor=a['vertices'],prediction=v['vertices'][0])
 shutil.copy2(B/'checkpoint/motion-latents.pt',P/'input/motion-latents.pt')
 for i in range(16,20):shutil.copy2(S/f'independent/{i:04d}.npz',P/f'input/spatial-{i:04d}.npz')
 scripts=['motion_seed_surface_tracking.py','sequential_surface_tracking.py','surface_guided_tracking.py','shape_preserving_surface.py']
 for n in scripts:shutil.copy2(R/'experiments'/n,P/'experiments'/n)
 (P/'experiments/__init__.py').write_text('')
 shutil.copy2(R/'experiments/run_turn_hop_motion_seed_gpu.py',P/'worker.py')
 prior=json.loads((Q/'protocol.json').read_text());decoder=json.loads((C/'protocol.json').read_text())
 params=prior['parameters']
 frozen=[B/'source.mp4',B/'output/deformations_vertices.npy',B/'output/deformations_faces.npy',B/'workflow-review.json',S/'workflow-review.json',Q/'workflow-review.json',Q/'candidate/output/deformations_vertices.npy',Q/'matches/0016.npz',C/'replay/windows/02-anchor.npz',C/'replay/windows/02-raw.npz',*list((S/'independent').glob('*.npz'))]
 protocol=dict(path='Same beagle turning hop, novel-motion video reconstruction',hypothesis='An articulated one-step decoder seed lets the unchanged surface refiner follow fast paws instead of locking them to a rigidly carried previous pose.',
  start_frame=15,output_frames=list(range(15,20)),predicted_frames=list(range(16,20)),context_frames=list(range(15,31)),parameters=params,
  stage='GPU StageII decoder only plus CPU spatial refinement; frozen StageI latents and spatial surfaces. No source or anchor generation, new rig or SkinTokens.',
  method='For each next frame, query the temporal decoder using corrected previous-frame vertices/normals and source/target times within fixed16-frame context. Use its predicted vertices directly as seed; no extra rigid alignment. Set surface owners around that seed. Keep symmetric attraction, confidence gates, shape prior and iteration budget unchanged.',
  timing='Four transitions at6fps. This is a15–19 challenge segment, not a full animation; no fabricated held poses outside it.',
  controls='Verify wrapper parity against the previous CPU fit with its exact stored rigid seed. First GPU15->16 prediction must reproduce saved window15–30 replay output; reuse that prediction for candidate, do not rerun.',
  decoder_control_max_coordinate_error=1e-6,
  review='Five poses source/raw/rigid-seed tracker/neural seed/refined candidate/spatial target in opposing and quarter views. Require paw tuck and landing crouch without returning ribbons; stronger match coverage or less strain cannot approve wrong action.',
  budget='One pod session, four StageII calls, four60-iteration spatial fits,1800s worker limit. No sweeps or complete generation rerun.',
  failure_policy='Stop on replay/control failure or nonfinite/unbounded output. Finite poor candidates may continue for the four-step diagnostic but are never qualified by completion.',
  representation='Dense recovered mesh diagnostic; no original textured mesh, skeleton, skin, contact or game export qualification',
  frozen_inputs={str(p.relative_to(R)):sha(p) for p in frozen},input_hashes={str(p.relative_to(P)):sha(p) for p in (P/'input').iterdir()},
  script_hashes={str(p.relative_to(P)):sha(p) for p in (P/'experiments').iterdir()},worker_sha256=sha(P/'worker.py'),upstream_hashes=decoder['upstream_hashes'],latent_item_hashes=decoder['latent_item_hashes'])
 (P/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 t0=time.time();solver=MotionSeedTracker(raw[0],faces,**params);target=np.load(S/'independent/0016.npz');seed=np.load(Q/'matches/0016.npz')['seed']
 y,stats,_=solver.step(seed,target['vertices'],target['faces']);expected=np.load(Q/'candidate/output/deformations_vertices.npy')[16]
 difference=float(np.max(abs(y.astype(np.float32)-expected)))
 control=dict(max_coordinate_error=difference,limit=1e-6,passed=difference<=1e-6,seconds=time.time()-t0,iterations=stats['iterations'])
 (P/'refiner-control.json').write_text(json.dumps(control,indent=2)+'\n');assert control['passed'],'Seed-wrapper changes refiner behavior'
 with tarfile.open(P/'input.tar.gz','w:gz') as tar:
  for name in ['protocol.json','worker.py','experiments','input']:tar.add(P/name,arcname=name)
 print('Prepared; refiner parity',control,flush=True)
if __name__=='__main__':main()
