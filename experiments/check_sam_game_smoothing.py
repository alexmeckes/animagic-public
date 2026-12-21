"""Matched 60fps Godot before/after surface motion, contacts and crossing checks."""
from pathlib import Path
import sys,json,os,subprocess
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from animagic import vcache
from transfer_sam_salvage import sha
B=ROOT/'experiments/out/salvage_sam_game_suite';O=ROOT/'experiments/out/salvage_sam_game_suite_smooth';r=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');H=float(np.ptp(r.verts_arm[:,2]));report={}
for action in ['walk','run','jump','use']:
 data={};measure={};folder=O/action;loop=action in ['walk','run']
 for kind,source,bake in [('before',B,24),('after',O,120)]:
  p=folder/(kind+'-engine.bin');subprocess.run(['godot','--headless','--path',str(O/'godot_probe'),'--script',str(ROOT/'experiments/sample_sam_game_action.gd'),'--',str(source/'salvage-game-suite.glb'),str(p),'60',str(bake),'select_loop' if loop else 'select_action',action],check=True)
  meta=json.loads(Path(str(p)+'.json').read_text());rest=np.fromfile(str(p)+'.rest.bin',np.float32).reshape(-1,3);dist,idx=cKDTree(rest).query(r.verts_arm);assert dist.max()<1e-5;V=np.fromfile(p,np.float32).reshape(meta['frames'],meta['vertices'],3)[:,idx];data[kind]=V
  acc=np.diff(V,n=2,axis=0)*60**2;jerk=np.diff(V,n=3,axis=0)*60**3
  m=dict(frames=len(V),fps=60,acceleration_rms=float(np.sqrt(np.mean(acc**2))),jerk_rms=float(np.sqrt(np.mean(jerk**2))),max_step=float(np.linalg.norm(np.diff(V,axis=0),axis=-1).max()),floor_min=float(V[:,:,2].min()),asset_sha256=sha(source/'salvage-game-suite.glb'))
  support=[]
  for bones in [[3,4],[7,8]]:
   ids=np.flatnonzero(r.weights[:,bones].sum(1)>.5);support.append(V[:,ids,2].min(1)<.01*H)
  m['both_clear_fraction']=float((~support[0]&~support[1]).mean());m['both_supported_fraction']=float((support[0]&support[1]).mean())
  if action=='use':
   prop=json.loads((B/action/'transfer-audit.json').read_text())['prop'];ids=np.flatnonzero(r.weights[:,21]>.5);distance=np.linalg.norm(V[:,ids]-np.array(prop['button_center']),axis=-1).min(1);m['button_distance_hold_max']=float(distance[round(35/24*60):round(57/24*60)].max())
  cache=folder/(kind+'-engine-cache.npz');vcache.save(cache,V,r.faces,fps=60,up='z');collision=folder/(kind+'-crossings.json')
  subprocess.run(['/Applications/Blender.app/Contents/MacOS/Blender','-b','-t','6','--python',str(ROOT/'animagic/blender/measure_intersections.py'),'--','--cache',str(cache),'--contract',str(B/action/'collision-contract.json'),'--out',str(collision)],check=True,env={**os.environ,'PYTHONPATH':str(ROOT)})
  m['crossings']=json.loads(collision.read_text())['coverage'];measure[kind]=m
 before,after=measure['before'],measure['after'];measure['change']=dict(acceleration_reduction=1-after['acceleration_rms']/before['acceleration_rms'],jerk_reduction=1-after['jerk_rms']/before['jerk_rms'],max_surface_deviation_fraction_height=float(np.linalg.norm(data['after']-data['before'],axis=-1).max()/H),floor_regression=max(0,before['floor_min']-after['floor_min']),both_clear_fraction_delta=after['both_clear_fraction']-before['both_clear_fraction'])
 measure['limits']='Matched actual engine playback,60fps,three loop repetitions or full one-shot. Complete-triangle arm/body crossings exclude rest-adjacent faces. No continuous collision, source 3D truth or contact repair claim.'
 (folder/'engine-smoothing-review.json').write_text(json.dumps(measure,indent=2)+'\n');report[action]=measure;print(action,json.dumps(measure['change']),flush=True)
(O/'engine-smoothing-review.json').write_text(json.dumps(report,indent=2)+'\n')
