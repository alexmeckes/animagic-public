from pathlib import Path
import json,numpy as np
from scipy.spatial.transform import Rotation
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.character_profile import descendants
from animagic.stages.cleanup import motion_vertices
from animagic.stages.ik import params_from_result
from animagic.stages.motion_quality import sha256
root=Path('experiments/out/salvage_motion_prior/source_completion');rig=load_rig('runs/salvage-pear/rig/rig_data.npz')
z=np.load(root/'observations.npz');v={k:z[k] for k in z.files};cam=PinholeCamera.from_blender(json.loads(Path('runs/salvage-pear/rig/turnaround/cameras.json').read_text())['cameras']['side_high'])
accepted=v['observation_mask']&(v['visibility']>=.5)&np.isfinite(v['tracks']).all(-1);ix={n:i for i,n in enumerate(rig.bone_names)};results={};states={}
for name in ['baseline','anchored']:
 z=np.load(root/name/'motion.npz');R,t=z['R'],z['t'];states[name]=(R,t);verts=motion_vertices(rig,R,t);px=np.stack([cam.project(x) for x in verts[:,v['vert_idx']]]);error=np.linalg.norm(px-v['tracks'],axis=-1);local,_=params_from_result(rig,R,t)
 regions={}
 for bone in ['L_Upperarm','R_Upperarm','L_Thigh','R_Thigh']:
  cols=rig.weights[v['vert_idx']][:,descendants(rig,bone)].sum(1)>.25;mask=accepted&cols[None];b=ix[bone]
  rot=Rotation.from_matrix(R[:,b]);speed=np.degrees((rot[:-1].inv()*rot[1:]).magnitude())*24
  regions[bone]={'accepted_point_frames':int(mask.sum()),'source_median_px':float(np.median(error[mask])) if mask.any() else None,'bone_rotation_speed_max_deg_s':float(speed.max()),'rotation_range_from_first_max_deg':float(np.degrees((rot[0].inv()*rot).magnitude()).max())}
 q=json.loads((root/name/'quality/report.json').read_text())['artifacts']['glb'];c=q['checks']
 results[name]={'accepted_source_median_px':float(np.median(error[accepted])),'accepted_source_p95_px':float(np.percentile(error[accepted],95)), 'regions':regions,'penetration_pct_diag':c['ground_penetration']['peak'],'acceleration_pct_diag_per_second2':c['abrupt_acceleration_pct_diag_per_second2']['peak'],'export_roundtrip_peak_pct_diag':c['export_roundtrip']['peak'],'edge_strain_pct':{p['bone']:p['checks']['edge_strain_pct']['peak'] for p in q['paws']}}
 # Dense consecutive samples around the strongest modified-leg angular change, plus opposite-side phases.
 peak=results[name]['regions']['R_Thigh']['bone_rotation_speed_max_deg_s']
R0,t0=states['baseline'];R1,t1=states['anchored'];report=json.loads((root/'anchored/completion.json').read_text());changed=np.zeros(R0.shape[:2],bool)
for c in report['changes']:
 if c['applied']:changed[np.ix_(c['missing_frames'],descendants(rig,c['target']))]=True
results['invariants']={'frozen_R_exact':bool(np.array_equal(R0[~changed],R1[~changed])),'frozen_t_exact':bool(np.array_equal(t0[~changed],t1[~changed]))}
report={'results':results,'scope':'Source error is accepted in-sample 2D fidelity, not 3D truth. Generic surface contacts do not certify running semantics. No loop or target-engine validation.', 'inputs':{str(p):sha256(p) for p in [root/'baseline/motion.npz',root/'anchored/motion.npz',root/'observations.npz']}}
(root/'anchored_evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
# Inspect consecutive actual-export frames around maximum far-leg velocity.
import cv2
from PIL import Image,ImageDraw,ImageFont
rot=Rotation.from_matrix(R1[:,ix['R_Thigh']]);worst=int(np.argmax((rot[:-1].inv()*rot[1:]).magnitude()))
frames=sorted(set([max(0,min(83,worst+i)) for i in range(-2,4)]+[0,13,27,40,54,67]))
for view in ['front','opposite']:
 sheet=Image.new('RGB',(1024,318*len(frames)));draw=ImageDraw.Draw(sheet)
 for col,name in enumerate(['baseline','anchored']):
  cap=cv2.VideoCapture(str(root/name/'review'/f'{view}.mp4'))
  for row,frame in enumerate(frames):
   cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,img=cap.read();assert ok
   sheet.paste(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)),(col*512,row*318+30));draw.text((col*512+8,row*318+8),f'{name} / source frame {84+frame}',fill='white')
  cap.release()
 sheet.save(root/'anchored_review'/f'{view}_temporal_sheet.jpg')
print('Temporal frames',frames,'worst transition',worst,worst+1)
