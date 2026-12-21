"""Frozen heading algorithm on the existing AI hop; no recovery edits or GPU calls."""
from pathlib import Path
import argparse,json,shutil
import numpy as np
from dog_heading_tracker import descriptor,costs,sha

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT/'experiments/out/dog_actionmesh_heading_tracker'
SOURCE=ROOT/'experiments/out/dog_actionmesh_turn_hop'
OUT=ROOT/'experiments/out/dog_ai_hop_heading'

def write(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')

def infer(paths,folder):
    """Unchanged numerical algorithm from dog_heading_tracker.track, without composition."""
    bank=json.loads((folder/'manifest.json').read_text())
    loss=costs([descriptor(p) for p in paths],[descriptor(folder/b['file']) for b in bank])
    angles=np.array([b['yaw_degrees'] for b in bank],float)
    delta=(angles[:,None]-angles[None,:]+180)%360-180
    transition=1e-7*delta**2
    dp=loss[0].copy();back=[]
    for row in loss[1:]:
        choices=dp[:,None]+transition
        back.append(choices.argmin(0));dp=row+choices.min(0)
    selected=[int(dp.argmin())]
    for b in back[::-1]:selected.append(int(b[selected[-1]]))
    selected=np.array(selected[::-1]);sub=[];gaps=[]
    for i,k in enumerate(selected):
        left,mid,right=loss[i,(k-1)%len(bank)],loss[i,k],loss[i,(k+1)%len(bank)]
        curvature=left+right-2*mid
        offset=np.clip(.5*(left-right)/max(curvature,1e-10),-.5,.5)*2
        sub.append(angles[k]+offset)
        outside=abs((angles-angles[k]+180)%360-180)>=30
        gaps.append(float(loss[i,outside].min()-mid))
    raw=np.rad2deg(np.unwrap(np.deg2rad(sub)))
    D=np.diff(np.eye(len(raw)),n=2,axis=0)
    smooth=np.linalg.solve(np.eye(len(raw))+.05*D.T@D,raw)
    relative=smooth-smooth[0]
    result=dict(relative_yaw_degrees=relative.tolist(),absolute_yaw_degrees=smooth.tolist(),unsmoothed_absolute_yaw_degrees=raw.tolist(),
        elevation_degrees=bank[0]['elevation_degrees'],selected_template_indices=selected.tolist(),
        selected_image_cost=[float(loss[i,k]) for i,k in enumerate(selected)],alternative_30deg_cost_gap=gaps)
    return result,loss

def prepare():
    OUT.mkdir(exist_ok=False)
    prior=json.loads((PREVIOUS/'protocol.json').read_text())
    inputs=sorted((SOURCE/'input').glob('*.png'));assert len(inputs)==31
    baseline=[SOURCE/'source.mp4',SOURCE/'raw-motion-review.json',SOURCE/'workflow-review.json',SOURCE/'output/deformations_vertices.npy',SOURCE/'output/deformations_faces.npy']
    bank_files=list((PREVIOUS/'coarse').glob('*.png'))+list((PREVIOUS/'fine').glob('*.png'))+[PREVIOUS/'coarse/manifest.json',PREVIOUS/'fine/manifest.json']
    script=ROOT/'experiments/dog_heading_tracker.py';shutil.copy2(script,OUT/'frozen-control-tracker.py')
    write('protocol.json',dict(motion_path='novel-motion video reconstruction, held-out AI appearance/articulation test',
        hypothesis='Same estimator tracks body heading despite AI appearance, independent head motion and crouch/jump silhouettes.',
        prior_protocol_sha256=sha(PREVIOUS/'protocol.json'),prior_tracker_sha256=sha(script),
        coarse=prior['coarse'],fine=prior['fine'],scoring=prior['scoring'],temporal=prior['temporal'],
        budget='One opening calibration, one fine bank at selected elevation if needed, one tracking pass. No retuning, video generation or GPU inference.',
        observed_before_inference=[{'frames':[0,1],'observation':'Body and head face screen-left.'},{'frames':list(range(2,8)),'observation':'Head turns toward camera while torso stays broadly side-on.'},{'frames':list(range(8,15)),'observation':'Deep crouch; torso remains broadly side-on, head toward camera.'},{'frames':[15,16,17,18,19,20],'observation':'Takeoff, turn through a near-frontal body view, then right-facing landing.'},{'frames':list(range(21,31)),'observation':'Broadly steady right-facing three-quarter standing finish.'}],
        evaluation='No true angles. Review direction/phase, head-body disagreement, turn reversals, static-ending drift, costs and ambiguity. Costs are not calibrated confidence or accuracy.',
        assumptions=['Fixed camera','Upright yaw approximates body orientation; pitch during jump can violate this','Original static mesh representative despite articulated head/limbs','Existing BRIA masks used unchanged'],
        representation='Original static textured mesh rotated only as heading visualization; not recovered hop, rig or repaired surface',
        recovery_policy='Existing torn recovery stays rejected and is not rotated, transferred, smoothed or fitted.',
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs+baseline+[SOURCE/'original-generated.glb',SOURCE/'model-preflight.json']},
        template_hashes={str(p.relative_to(ROOT)):sha(p) for p in bank_files}))
    # Regression before testing held-out AI clip; saved control result is immutable.
    control_paths=sorted((ROOT/'experiments/out/dog_actionmesh_rotation_control/combined/input').glob('*.png'))
    result,loss=infer(control_paths,PREVIOUS/'fine');expected=json.loads((PREVIOUS/'heading.json').read_text())
    errors={k:float(np.max(abs(np.asarray(result[k])-np.asarray(expected[k])))) for k in ['relative_yaw_degrees','absolute_yaw_degrees','unsmoothed_absolute_yaw_degrees','selected_image_cost','alternative_30deg_cost_gap']}
    assert max(errors.values())<1e-8,errors
    assert result['selected_template_indices']==expected['selected_template_indices']
    write('regression.json',dict(status='passed',max_absolute_differences=errors,prior_heading_sha256=sha(PREVIOUS/'heading.json'),adapter_sha256=sha(__file__)))
    bank=json.loads((PREVIOUS/'coarse/manifest.json').read_text())
    loss=costs([descriptor(inputs[0])],[descriptor(PREVIOUS/'coarse'/b['file']) for b in bank])[0]
    k=int(loss.argmin());write('calibration.json',dict(best=bank[k],loss=float(loss[k]),candidates=[dict(**b,loss=float(v)) for b,v in zip(bank,loss)],source='Opening AI frame only; source camera metadata not used'))
    old=json.loads((PREVIOUS/'fine/manifest.json').read_text())
    if bank[k]['elevation_degrees']==old[0]['elevation_degrees']:(OUT/'fine').symlink_to(PREVIOUS/'fine',target_is_directory=True)
    print(json.dumps(dict(calibration=bank[k],loss=float(loss[k]),fine_bank_reused=(OUT/'fine').exists(),regression=errors)))

def track():
    assert not (OUT/'heading.json').exists(),'Preserve first test; do not sweep'
    result,loss=infer(sorted((SOURCE/'input').glob('*.png')),OUT/'fine')
    result.update(fps=6,source='Existing AI-hop masked frames',ground_truth_angles=None,
        inference_script_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),
        confidence_policy='Cost gaps are uncalibrated; no precise angular accuracy claim',
        representations='Heading data only; no mesh recovery or articulation was changed')
    write('heading.json',result);np.save(OUT/'image-costs.npy',loss)
    y=np.array(result['relative_yaw_degrees']);gap=np.array(result['alternative_30deg_cost_gap']);c=np.array(result['selected_image_cost'])
    control=json.loads((PREVIOUS/'heading.json').read_text())
    metrics=dict(ending_estimate_degrees=float(y[-1]),max_step_degrees=float(abs(np.diff(y)).max()),
        ending_frames=list(range(21,31)),ending_range_degrees=float(np.ptp(y[21:])),ending_max_step_degrees=float(abs(np.diff(y[21:])).max()),
        minimum_30degree_alternative_gap=float(gap.min()),gap_negative_frames=np.where(gap<0)[0].tolist(),
        median_selected_cost=float(np.median(c)),control_median_selected_cost=float(np.median(control['selected_image_cost'])),
        rows=[dict(frame=i,seconds=i/6,yaw=float(y[i]),absolute_yaw=float(result['absolute_yaw_degrees'][i]),cost=float(c[i]),gap=float(gap[i])) for i in range(31)],
        accuracy='Unknown: AI source has no calibrated 3D heading truth',recovery_rejection='Unchanged')
    write('measurements.json',metrics);print(json.dumps(metrics,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','track']);a=p.parse_args();globals()[a.stage]()
