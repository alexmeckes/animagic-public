"""Pixel/template heading experiment. Inference does not open motion truth files.

Run `prepare`, render coarse bank, `calibrate`, render fine bank, `track`.
All numerical evaluation against hidden truth lives in a separate script.
"""
from pathlib import Path
import argparse, hashlib, json
import cv2
import numpy as np
from scipy.spatial import cKDTree
from measure_dog_rotation_control import rigid

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / 'experiments/out/dog_actionmesh_rotation_control'
SOURCE = ROOT / 'experiments/out/dog_actionmesh_turn_hop'
OUT = ROOT / 'experiments/out/dog_actionmesh_heading_tracker'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')

def descriptor(path):
    rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert rgba is not None and rgba.shape[2] == 4
    yy, xx = np.where(rgba[:, :, 3] > 127)
    assert len(xx) > 50, path
    crop = rgba[yy.min():yy.max()+1, xx.min():xx.max()+1].astype(np.float32)/255
    h, w = crop.shape[:2]; scale = 144 / max(h, w)
    crop = cv2.resize(crop, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((160, 160, 4), np.float32)
    y = (160-crop.shape[0])//2; x = (160-crop.shape[1])//2
    canvas[y:y+crop.shape[0], x:x+crop.shape[1]] = crop
    # Premultiplied RGB and alpha, preserving aspect; mask dominates lighting.
    canvas[:, :, :3] *= canvas[:, :, 3:4]
    channel = np.sqrt(np.array([.35/3]*3 + [.65], np.float32))
    spatial = np.ones((160, 160, 1), np.float32)
    spatial[112:] = .5  # Moving feet are less informative about whole-body yaw.
    return (canvas * channel * np.sqrt(spatial)).reshape(-1)

def costs(observations, templates):
    # Sum channel errors, mean spatial error. Float64 for near-identical views.
    a = np.asarray(observations, np.float64); b = np.asarray(templates, np.float64)
    return np.maximum(0, (np.sum(a*a,1)[:,None] + np.sum(b*b,1)[None,:] - 2*a@b.T)/(160*160))

def prepare():
    OUT.mkdir(exist_ok=False)
    inputs = sorted((CONTROL/'combined/input').glob('*.png'))
    assert len(inputs) == 31
    write('protocol.json', dict(
        hypothesis='Recover image-relative heading independently, then compose with the same combined-video ActionMesh output.',
        motion_path='novel-motion video reconstruction; controlled synthetic test',
        representation='Native recovered surface plus rigid heading; no bones or original-mesh transfer',
        allowed_inputs=['combined/input RGBA frames', 'original-generated.glb and model-preflight normalization', 'original-mesh.npz', 'combined/aligned-recovery.npz for composition only'],
        withheld=['truth.npz and root_rotation', 'camera.json', 'articulation/no-turn frames and recovery', 'factorized-oracle output'],
        assumptions=['Fixed orthographic camera', 'Upright yaw about original +Z', 'Original mesh opening pose is representative', 'Exact synthetic alpha available', 'Camera elevation estimated from first frame; initial yaw defines relative heading zero', 'No world trajectory/contact estimation'],
        coarse=dict(elevations_degrees=list(range(-10,41,10)), yaw_degrees=list(range(-180,180,10))),
        fine=dict(yaw_degrees=list(range(-180,180,2)), elevation='coarse first-frame best'),
        scoring=dict(size=160, interior=144, mask_weight=.65, rgb_weight=.35, bottom_30_percent_weight=.5),
        temporal=dict(circular_dp_velocity_weight=1e-7, quadratic_subgrid=True, second_difference_regularization=.05),
        budget='One coarse calibration, one full fine bank, one inference; no truth-based tuning; local only',
        thresholds='Descriptive errors and explicit visual review, not production qualification',
        limitations=['Same mesh, materials and renderer as synthetic input are an optimistic control', 'No learned depth, pitch, roll, occluded articulation or paw repair'],
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs + [SOURCE/'original-generated.glb',SOURCE/'model-preflight.json',SOURCE/'original-mesh.npz',CONTROL/'combined/aligned-recovery.npz']},
        scripts={str(Path(__file__).relative_to(ROOT)):sha(__file__)}))

def calibrate():
    bank = json.loads((OUT/'coarse/manifest.json').read_text())
    loss = costs([descriptor(CONTROL/'combined/input/0000.png')], [descriptor(OUT/'coarse'/x['file']) for x in bank])[0]
    k = int(np.argmin(loss))
    write('calibration.json',dict(best=bank[k], loss=float(loss[k]), candidates=[dict(**b,loss=float(v)) for b,v in zip(bank,loss)], truth_camera_used=False))
    print(json.dumps(dict(best=bank[k],loss=float(loss[k]))))

def track():
    bank = json.loads((OUT/'fine/manifest.json').read_text())
    paths = sorted((CONTROL/'combined/input').glob('*.png'))
    loss = costs([descriptor(p) for p in paths], [descriptor(OUT/'fine'/b['file']) for b in bank])
    angles = np.array([b['yaw_degrees'] for b in bank], float)
    delta = (angles[:,None]-angles[None,:]+180)%360-180
    transition = 1e-7*delta**2
    dp = loss[0].copy(); back=[]
    for row in loss[1:]:
        choices = dp[:,None]+transition
        back.append(choices.argmin(0));dp=row+choices.min(0)
    selected=[int(dp.argmin())]
    for b in back[::-1]:selected.append(int(b[selected[-1]]))
    selected=np.array(selected[::-1])
    sub=[]; gaps=[]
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
    # Freeze inferred observations before any evaluator is invoked.
    write('heading.json',dict(relative_yaw_degrees=relative.tolist(), absolute_yaw_degrees=smooth.tolist(), unsmoothed_absolute_yaw_degrees=raw.tolist(),
        elevation_degrees=bank[0]['elevation_degrees'], selected_template_indices=selected.tolist(),
        selected_image_cost=[float(loss[i,k]) for i,k in enumerate(selected)], alternative_30deg_cost_gap=gaps,
        confidence_policy='Cost gaps are diagnostics, not calibrated probabilities',
        temporal_policy='Full-circle image-cost DP, subgrid quadratic estimate, weak second-difference regularization; no action timing or target angle',
        input_protocol_sha256=sha(OUT/'protocol.json'), inference_script_sha256=sha(__file__),
        truth_read=False, no_turn_clip_read=False))
    np.save(OUT/'image-costs.npy',loss)
    # Recovered body yaw is factored out; preserve pitch, roll and all local shape.
    original=np.load(SOURCE/'original-mesh.npz')['vertices']
    data=np.load(CONTROL/'combined/aligned-recovery.npz');v=data['vertices'];faces=data['faces']
    mapped=original[cKDTree(original).query(v[0])[1]]
    torso=(mapped[:,2]>.23)&(mapped[:,2]<.37)&(mapped[:,1]>-.13)&(mapped[:,1]<.23)
    assert torso.sum()>30
    pivot=v[0,torso].mean(0);result=[];rotations=[];recovered=[]
    for i,p in enumerate(v):
        R,_=rigid(v[0,torso],p[torso]);yaw=np.arctan2(R[1,0],R[0,0]);recovered.append(float(np.rad2deg(yaw)))
        angle=np.deg2rad(relative[i])-yaw
        Q=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
        result.append((p-pivot)@Q.T+pivot);rotations.append(Q)
    np.savez_compressed(OUT/'candidate.npz',vertices=np.array(result),faces=faces,correction_rotation=np.array(rotations),pivot=pivot,torso_mask=torso)
    write('composition.json',dict(input='combined/aligned-recovery.npz', heading_sha256=sha(OUT/'heading.json'), candidate_sha256=sha(OUT/'candidate.npz'),
        recovered_yaw_degrees=recovered, pivot=pivot.tolist(), torso_points=int(torso.sum()),
        policy='Replace estimated torso yaw with video-relative yaw; fixed opening torso-centroid pivot. Preserve residual pitch/roll and every within-frame distance.',
        trajectory='Uncalibrated; no claim of root travel/contact recovery', no_truth_or_no_turn_clip_used=True))
    print(json.dumps(dict(relative_yaw_degrees=relative.tolist(), min_30deg_gap=min(gaps))))

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','calibrate','track']);args=parser.parse_args()
    globals()[args.stage]()
