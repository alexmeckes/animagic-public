"""Evaluate all declared control gates, including neutral drift, and hop regressions."""
from pathlib import Path
import json,sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dog_crouch_control import OUT,CAL,BASE,read,save,load_rig
from calibrate_dog_skintokens import measure

r=load_rig(CAL/'rig_data.npz');t=np.load(OUT/'truth.npz');H=float(np.ptp(r.verts_arm[:,2]));g=read(OUT/'protocol.json')['gates']
control={}
for name in ['original_bounds','front_elbow_bounds','limb_observations']:
    p=OUT/name/'orientation';m=np.load(p/'motion.npz');v=np.load(p/'evaluated.npz')['vertices']
    e=np.linalg.norm(v-t['vertices'],axis=-1);j=np.linalg.norm(m['position']-t['position'],axis=-1)
    rr=m['R'][:,[15,5,24,29]]@t['R'][:,[15,5,24,29]].swapaxes(-1,-2)
    a=np.rad2deg(np.arccos(np.clip((np.trace(rr,axis1=-2,axis2=-1)-1)/2,-1,1)))
    metric=dict(joint_rms_over_height=float(np.sqrt((j*j).mean())/H),skin_p95_over_height=float(np.percentile(e,95)/H),
        paw_angle_max_degrees=float(a.max()),per_pose_paw_angle_degrees=a.tolist(),
        neutral_pose_max_error=float(e[[0,4]].max()),source_p95_pixels=read(p/'fit-metrics.json')['source_visible_p95_pixels'],
        per_joint_max_error=j.max(0).tolist(),skin_deformation=measure(r,v))
    metric['gates']=dict(joints=metric['joint_rms_over_height']<=g['joint_rms_over_height_max'],
        skin=metric['skin_p95_over_height']<=g['skin_p95_over_height_max'],pixels=metric['source_p95_pixels']<=g['source_p95_pixels_max'],
        paw_orientation=metric['paw_angle_max_degrees']<=g['paw_axis_rotation_max_degrees'],
        neutral=metric['neutral_pose_max_error']<=g['neutral_skin_error_max'])
    metric['passed']=all(metric['gates'].values());control[name]=metric
save(OUT/'control-validation.json',dict(candidates=control,thresholds=g,
    note='Original metrics.json reports four recovery dimensions; this final assessment also enforces the declared exact-neutral bound. No candidate passes every gate.',
    scope='Exact nine-marker 2D/3D control with optional six intermediate joint2D observations, including hidden joints; no detector or video inference validation.'))
p=OUT/'hop_elbow_bounds/orientation';old=np.load(BASE/'evaluated.npz')['vertices'];new=np.load(p/'evaluated.npz')['vertices']
bm,cm=measure(r,old),measure(r,new);regions={}
for name in bm:
    a=np.array(bm[name]['p95_log_strain']);b=np.array(cm[name]['p95_log_strain'])
    regions[name]=dict(baseline=bm[name],candidate=cm[name],p95_comparison_pass=bool(np.all(b<=a*1.1+.01)))
oldq=np.load(BASE/'motion.npz');newq=np.load(p/'motion.npz')
sole=lambda q:np.rad2deg(np.arccos(np.clip(q['R'][:,[15,5,24,29]][:,:,2,2],-1,1))).tolist()
save(OUT/'hop-validation.json',dict(
    source_p95_pixels=dict(baseline=read(BASE/'fit-metrics.json')['source_visible_p95_pixels'],candidate=read(p/'fit-metrics.json')['source_visible_p95_pixels']),
    sole_axis_tilt_degrees=dict(baseline=sole(oldq),candidate=sole(newq)),regions=regions,
    representation=read(p/'export-record.json'),blender_roundtrip=read(p/'roundtrip.json'),
    motion_status='rejected',reason='Changing the elbow range alone leaves the over-compressed landing and paw orientation errors. Intermediate source observations have not been added to the real hop.'))
for name,m in control.items():print(name,{k:v for k,v in m.items() if k not in ['skin_deformation','per_pose_paw_angle_degrees','per_joint_max_error']})
print('Hop failing regional comparisons:',[n for n,x in regions.items() if not x['p95_comparison_pass']])
