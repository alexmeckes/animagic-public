"""Second bounded hypothesis: homologous anatomical descriptor bank.

Names identify regions, not tracked surface vertices. Side identity is inferred
from the rest camera, while descriptors may use the opposite limb as a donor.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from animagic.rig import load_rig
from experiments.salvage_goofy_fall import CHAR, dump, sha
from experiments.salvage_fall_anatomical import (
    OUT as BASELINE, VIEWS, ANGLES, LIMITS, Features, anchors, bounds,
    fg, feature_points, read_frames, overlay,
)

OUT = Path('experiments/out/salvage_fall_anatomical_bank')


def bank_features(references, all_items, features):
    bank=[]
    for angle, image in references.items():
        points=feature_points(image); ip=np.rint(points).astype(int)
        mask=fg(image)[ip[:,1],ip[:,0]]
        for item in all_items[angle]:
            if item['status']!='available': continue
            dist=np.linalg.norm(points-np.array(item['rest_pixel']),axis=1)
            q=int(np.flatnonzero(mask)[np.argmin(dist[mask])])
            bank.append(dict(angle=angle,name=item['name'],part=item['name'].split('_',1)[1],
                             feature=features[angle][q],patch=points[q],
                             rest_pixel=item['rest_pixel']))
    return bank


def match_bank(ref,target,tf,items,bank,references,all_features):
    tp=feature_points(target); ip=np.rint(tp).astype(int)
    tm=fg(target)[ip[:,1],ip[:,0]]
    rlo,rhi=bounds(ref); tlo,thi=bounds(target)
    scale=float((thi[1]-tlo[1])/(rhi[1]-rlo[1])); shift=(tlo+thi)/2-scale*(rlo+rhi)/2
    radius=LIMITS['search_radius_height']*(thi[1]-tlo[1])
    similarities=tf@np.stack([b['feature'] for b in bank]).T
    rows=[]
    for item in items:
        row={k:v for k,v in item.items() if k!='vertex_id'}
        row.update(kind='anatomical_region_seed_not_vertex_or_joint_center',
                   side_identity='inferred_from_rest_camera_and_spatial_prior')
        if item['status']!='available': rows.append(row); continue
        part=item['name'].split('_',1)[1]
        bids=np.array([i for i,b in enumerate(bank) if b['part']==part])
        prior=np.array(item['rest_pixel'])*scale+shift
        eligible=tm & (np.linalg.norm(tp-prior,axis=1)<=radius)
        if not eligible.any():
            row.update(status='rejected',reasons=['no_foreground_candidate']);rows.append(row);continue
        score=similarities[:,bids].max(1)
        qids=np.flatnonzero(eligible); j=int(qids[score[qids].argmax()]); point=tp[j]
        donor_id=int(bids[similarities[j,bids].argmax()]); donor=bank[donor_id]
        ri=references[donor['angle']]; rp=feature_points(ri); rpi=np.rint(rp).astype(int)
        rm=fg(ri)[rpi[:,1],rpi[:,0]]
        reverse=all_features[donor['angle']]@tf[j]; reverse[~rm]=-np.inf
        back=int(reverse.argmax()); cycle=float(np.linalg.norm(rp[back]-donor['rest_pixel']))
        rivals=eligible & (np.linalg.norm(tp-point,axis=1)>LIMITS['nonlocal_radius_px'])
        margin=float(score[j]-score[rivals].max()) if rivals.any() else None
        reasons=[]
        if score[j]<LIMITS['min_cosine']:reasons.append('weak_feature_similarity')
        if cycle>LIMITS['cycle_px']:reasons.append('reverse_match_wrong_donor_region')
        if margin is not None and margin<LIMITS['nonlocal_margin']:reasons.append('ambiguous_nonlocal_match')
        row.update(status='proposal' if not reasons else 'rejected',reasons=reasons,
                   pixel=point.tolist(),spatial_prior=prior.tolist(),cosine=float(score[j]),
                   cycle_px=cycle,nonlocal_margin=margin,donor_name=donor['name'],donor_angle=donor['angle'])
        rows.append(row)
    for i,row in enumerate(rows):
        if 'pixel' not in row:continue
        collision=[r['name'] for k,r in enumerate(rows) if k!=i and r.get('pixel')==row['pixel']]
        if collision: row['reasons'].append('shared_patch_with_'+','.join(collision));row['status']='rejected'
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(hypothesis='Same anatomical region on either limb and other rest angles supplies appearance donors; spatial prior keeps intended side.',
                  reason='First fixed descriptor test returned only one far elbow and zero far hands; recolor control coverage was 30/48.',
                  budget='One fixed bank; unchanged numeric rejection limits; five views plus known transformed controls. No threshold sweeps.',
                  limits=LIMITS,baseline_sha256=sha(BASELINE/'report.json'),
                  baseline_protocol_sha256=sha(BASELINE/'protocol.json'),script_sha256=sha(Path(__file__)),
                  limits_of_evidence='Region seeds only. No unique surface vertex correspondence or joint center; generated camera and side assignment remain inferred.',
                  solver_gate='Require complete proposed far shoulder/elbow/hand coverage in two views, control precision >=0.9, visual inspection, then temporal/camera validation before any solver use.')
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:dump(p,protocol)
    rig=load_rig(CHAR/'rig/rig_data.npz');extract=Features()
    refs={a:cv2.imread(str(VIEWS/'rest_views'/f'v{a}.png')) for a in ANGLES}
    items={a:anchors(rig,a,refs[a]) for a in ANGLES}
    features={a:extract(refs[a],f'v{a}_rest') for a in ANGLES}
    bank=bank_features(refs,items,features); reports={}; visual=[];controls_visual=[]
    for i,a in enumerate(ANGLES):
        video=VIEWS/'outputs'/('000000_process_input.mp4' if i==0 else f'000000_v{i:03d}.mp4')
        target=read_frames(video)[0];tf=extract(target,f'v{a}_generated_0')
        rows=match_bank(refs[a],target,tf,items[a],bank,refs,features)
        matrix=np.array([[.88,0,34],[0,.88,45]],np.float32)
        hsv=cv2.cvtColor(refs[a],cv2.COLOR_BGR2HSV);hsv[...,0]=(hsv[...,0].astype(int)+70)%180
        control=cv2.warpAffine(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),matrix,(576,576),borderValue=(235,235,235))
        cr=match_bank(refs[a],control,extract(control,f'v{a}_control'),items[a],bank,refs,features)
        for row in cr:
            if 'pixel' not in row:continue
            truth=matrix[:,:2]@np.array(row['rest_pixel'])+matrix[:,2]
            row.update(truth_pixel=truth.tolist(),error_px=float(np.linalg.norm(np.array(row['pixel'])-truth)))
        accepted=[r for r in cr if r['status']=='proposal']
        precision=float(np.mean([r['error_px']<=LIMITS['control_max_error_px'] for r in accepted])) if accepted else None
        far=[r['name'] for r in rows if r['status']=='proposal' and r['name'] in ['R_shoulder','R_elbow','R_hand']]
        report=dict(rows=rows,control=cr,control_proposals=len(accepted),control_precision=precision,
                    proposals=sum(r['status']=='proposal' for r in rows),far_arm_proposals=far)
        reports[f'v{a}']=report;dump(OUT/f'v{a}.json',report)
        visual.append(overlay(target,rows,f'+{a} anatomical bank: green=proposal'))
        controls_visual.append(overlay(control,cr,f'+{a} affine/recolor control'))
        print(a,report['proposals'],far,'control',len(accepted),precision,flush=True)
    dump(OUT/'report.json',reports)
    cv2.imwrite(str(OUT/'initial_matches.jpg'),np.concatenate(visual,axis=1))
    cv2.imwrite(str(OUT/'control_matches.jpg'),np.concatenate(controls_visual,axis=1))


if __name__=='__main__':main()
