"""Bounded local anatomical surface-correspondence diagnostic, not joint detection.

Uses pinned DINOv2 grayscale patch features and a rest-pose spatial prior.
Surface labels come from the rig; neither generated pixels nor labels establish
true 3D anatomy. No IK constraints are exported by this diagnostic.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from experiments.salvage_goofy_fall import CHAR, dump, sha
from experiments.salvage_fall_multiview import OUT as VIEWS

OUT = Path('experiments/out/salvage_fall_anatomical')
REV = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
MODEL = 'dinov2_vits14_reg'
SIZE = 560
GRID = 40
ANGLES = [0, 60, 120, 180, 240]
# Fixed before evaluation. These are diagnostic tolerances, not solver defaults.
LIMITS = dict(search_radius_height=.18, min_cosine=.60, cycle_px=28.8,
              nonlocal_margin=.02, nonlocal_radius_px=43.2,
              control_max_error_px=28.8, control_precision_min=.9)
PARTS = [('shoulder', 'Upperarm', True), ('elbow', 'Forearm', True),
         ('hand', 'Hand', False), ('hip', 'Thigh', True),
         ('knee', 'Calf', True), ('foot', 'Foot', False)]


def read_frames(path):
    cap = cv2.VideoCapture(str(path)); frames = []
    while True:
        ok, frame = cap.read()
        if not ok: break
        frames.append(frame)
    cap.release()
    return frames


def fg(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return (hsv[..., 1] > 60) & (hsv[..., 2] > 40)


def bounds(image):
    y, x = np.where(fg(image))
    return np.array([x.min(), y.min()]), np.array([x.max(), y.max()])


def feature_points(image):
    h, w = image.shape[:2]
    x, y = np.meshgrid((np.arange(GRID)+.5)*w/GRID,
                       (np.arange(GRID)+.5)*h/GRID)
    return np.stack([x.ravel(), y.ravel()], 1)


class Features:
    def __init__(self):
        self.model = torch.hub.load(f'facebookresearch/dinov2:{REV}', MODEL,
                                    trust_repo=True).eval().to('mps')

    def __call__(self, image, name):
        path = OUT/'features'/f'{name}.npz'
        key = __import__('hashlib').sha256(image.tobytes()).hexdigest()
        if path.exists():
            with np.load(path) as z:
                assert str(z['image_hash']) == key
                return z['features']
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rgb = np.repeat(cv2.resize(gray, (SIZE, SIZE))[..., None], 3, axis=2)
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()[None]/255
        tensor = (tensor-torch.tensor([.485,.456,.406])[None,:,None,None]) / torch.tensor([.229,.224,.225])[None,:,None,None]
        with torch.inference_mode():
            f = self.model.forward_features(tensor.to('mps'))['x_norm_patchtokens'][0]
            f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, features=f, image_hash=key)
        return f


def anchors(rig, angle, image):
    z = np.load(VIEWS/'rest_views'/f'v{angle}_projection.npz')
    pixels, visible = z['pixels'], z['visible']
    cameras = json.loads((VIEWS/'cameras.json').read_text())['cameras']
    cam = PinholeCamera.from_blender(cameras[f'v{angle}'])
    heads = cam.project(rig.arm_to_world(rig.heads))
    dominant = rig.weights.argmax(1)
    result = []
    for side in ['L', 'R']:
        for label, suffix, use_head in PARTS:
            bone = rig.bone_names.index(side+'_'+suffix)
            ids = np.flatnonzero(visible & (dominant == bone))
            item = dict(name=side+'_'+label, bone=rig.bone_names[bone],
                        visible_vertices=len(ids), kind='surface_anchor_not_joint_center')
            if len(ids) < 4:
                item.update(status='unavailable_in_rest_view')
            else:
                target = heads[bone] if use_head else pixels[ids].mean(0)
                idx = int(ids[np.linalg.norm(pixels[ids]-target, axis=1).argmin()])
                item.update(status='available', vertex_id=idx, rest_pixel=pixels[idx].tolist())
            result.append(item)
    return result


def match(ref, target, rf, tf, items):
    rp, tp = feature_points(ref), feature_points(target)
    ri, ti = np.rint(rp).astype(int), np.rint(tp).astype(int)
    rm, tm = fg(ref)[ri[:,1],ri[:,0]], fg(target)[ti[:,1],ti[:,0]]
    rlo, rhi = bounds(ref); tlo, thi = bounds(target)
    scale = float((thi[1]-tlo[1])/(rhi[1]-rlo[1]))
    shift = (tlo+thi)/2 - scale*(rlo+rhi)/2
    radius = LIMITS['search_radius_height']*(thi[1]-tlo[1])
    results = []
    for seed in items:
        row = dict(seed)
        if seed['status'] != 'available':
            results.append(row); continue
        p = np.array(seed['rest_pixel']); prior = p*scale+shift
        rdist = np.linalg.norm(rp-p, axis=1)
        qi = np.flatnonzero(rm)[np.argmin(rdist[rm])]
        eligible = tm & (np.linalg.norm(tp-prior, axis=1) <= radius)
        if not eligible.any():
            row.update(status='rejected', reasons=['no_foreground_candidate']); results.append(row); continue
        sim = tf @ rf[qi]
        candidates = np.flatnonzero(eligible)
        j = int(candidates[np.argmax(sim[candidates])]); point = tp[j]
        reverse = rf @ tf[j]; reverse[~rm] = -np.inf
        back = int(reverse.argmax()); cycle = float(np.linalg.norm(rp[back]-p))
        rivals = eligible & (np.linalg.norm(tp-point, axis=1) > LIMITS['nonlocal_radius_px'])
        margin = float(sim[j]-sim[rivals].max()) if rivals.any() else None
        reasons = []
        if sim[j] < LIMITS['min_cosine']: reasons.append('weak_feature_similarity')
        if cycle > LIMITS['cycle_px']: reasons.append('reverse_match_wrong_region')
        if margin is not None and margin < LIMITS['nonlocal_margin']: reasons.append('ambiguous_nonlocal_match')
        row.update(status='proposal' if not reasons else 'rejected', reasons=reasons,
                   pixel=point.tolist(), spatial_prior=prior.tolist(),
                   cosine=float(sim[j]), cycle_px=cycle, nonlocal_margin=margin,
                   reference_patch=rp[qi].tolist(), reverse_pixel=rp[back].tolist())
        results.append(row)
    # Distinct anatomical regions must not silently collapse onto a shared patch.
    for i, row in enumerate(results):
        if row.get('pixel') is None: continue
        collisions = [r['name'] for k,r in enumerate(results) if k != i and r.get('pixel') == row['pixel']]
        if collisions:
            row['reasons'].append('shared_patch_with_'+','.join(collisions)); row['status'] = 'rejected'
    return results


def overlay(image, rows, title):
    canvas = image.copy()
    for r in rows:
        if 'pixel' not in r: continue
        xy = tuple(np.rint(r['pixel']).astype(int)); good = r['status']=='proposal'
        color = (70,230,50) if good else (50,70,230)
        cv2.circle(canvas, xy, 5, color, 2)
        cv2.putText(canvas, r['name'], (xy[0]+5,xy[1]-5), cv2.FONT_HERSHEY_SIMPLEX,.38,color,1,cv2.LINE_AA)
    cv2.rectangle(canvas,(0,0),(576,30),(28,25,25),-1)
    cv2.putText(canvas,title,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    return canvas


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rig = load_rig(CHAR/'rig/rig_data.npz')
    videos = [VIEWS/'outputs'/('000000_process_input.mp4' if i==0 else f'000000_v{i:03d}.mp4') for i in range(5)]
    inputs = [*videos, VIEWS/'cameras.json', VIEWS/'protocol.json', VIEWS/'correspondence/report.json', CHAR/'rig/rig_data.npz']
    inputs += [VIEWS/'rest_views'/f'v{a}{s}' for a in ANGLES for s in ['.png','_projection.npz']]
    protocol = dict(hypothesis='Grayscale DINOv2 features plus bounded rest geometry recover anatomical surface seeds despite invented tracking colors.',
                    workflow='Novel-motion video reconstruction; after SV4D view generation, before tracking/fusion/reconstruction.',
                    rig='Reused conditioned SkinTokens rig, unqualified; no new rigging or deformation changes.',
                    services='Local PyTorch MPS only. No RunPod, fal, R-DMesh or SkinTokens call.',
                    model=MODEL, revision=REV, limits=LIMITS,
                    budget='One descriptor configuration on five first views, with identity and affine/recolor controls. Temporal work only after inspection.',
                    evidence='Anatomical names from rig and spatial prior are inferred. Generated views are inferred imagery. Surface proxies are not joint centers.',
                    source_times=json.loads((VIEWS/'protocol.json').read_text())['source_times'],
                    input_hashes={str(p):sha(p) for p in inputs}, script_sha256=sha(Path(__file__)))
    dest=OUT/'protocol.json'
    if dest.exists(): assert json.loads(dest.read_text())==protocol, 'Protocol changed; use a new output directory'
    else: dump(dest,protocol)
    features = Features(); reports={}; visual=[]; control_visual=[]
    for angle, video in zip(ANGLES,videos):
        ref = cv2.imread(str(VIEWS/'rest_views'/f'v{angle}.png'))
        target = read_frames(video)[0]; items = anchors(rig,angle,ref)
        rf=features(ref,f'v{angle}_rest'); tf=features(target,f'v{angle}_generated_0')
        actual=match(ref,target,rf,tf,items)
        matrix=np.array([[.88,0,34],[0,.88,45]],np.float32)
        hsv=cv2.cvtColor(ref,cv2.COLOR_BGR2HSV); hsv[...,0]=(hsv[...,0].astype(int)+70)%180
        control=cv2.warpAffine(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),matrix,(576,576),borderValue=(235,235,235))
        controls={}
        for name,img,f,m in [('identity',ref,rf,np.array([[1,0,0],[0,1,0]])),
                             ('affine_recolor',control,features(control,f'v{angle}_control'),matrix)]:
            rows=match(ref,img,rf,f,items)
            for row in rows:
                if 'pixel' not in row: continue
                truth=m[:,:2]@np.array(row['rest_pixel'])+m[:,2]
                row.update(truth_pixel=truth.tolist(),error_px=float(np.linalg.norm(np.array(row['pixel'])-truth)))
            accepted=[r for r in rows if r['status']=='proposal']
            correct=[r for r in accepted if r['error_px']<=LIMITS['control_max_error_px']]
            controls[name]=dict(rows=rows,proposals=len(accepted),correct=len(correct),
                                precision=len(correct)/max(1,len(accepted)),
                                available=sum(r['status']=='available' for r in items))
            if name=='affine_recolor': control_visual.append(overlay(img,rows,f'+{angle}: known affine + recolor control'))
        report=dict(rows=actual,controls=controls,proposals=sum(r['status']=='proposal' for r in actual),
                    far_arm_proposals=[r['name'] for r in actual if r['status']=='proposal' and r['name'] in ['R_shoulder','R_elbow','R_hand']],
                    status='diagnostic_only_pending_visual_temporal_and_camera_checks')
        reports[f'v{angle}']=report
        dump(OUT/f'v{angle}.json',report)
        visual.append(overlay(target,actual,f'+{angle}: green=proposal; red=rejected'))
        print(angle,report['proposals'],report['far_arm_proposals'],{k:(v['proposals'],v['precision']) for k,v in controls.items()},flush=True)
    dump(OUT/'report.json',reports)
    cv2.imwrite(str(OUT/'initial_matches.jpg'),np.concatenate(visual,axis=1))
    cv2.imwrite(str(OUT/'control_matches.jpg'),np.concatenate(control_visual,axis=1))
    checkpoint=Path.home()/'.cache/torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth'
    dump(OUT/'model.json',dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),revision=REV,torch=torch.__version__))


if __name__=='__main__': main()
