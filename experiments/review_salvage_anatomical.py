"""Summarize frozen preflight diagnostics; never promote them to IK observations."""
import json
from pathlib import Path

import cv2
import numpy as np

from experiments.salvage_fall_anatomical import OUT as FIRST, VIEWS, read_frames, overlay
from experiments.salvage_fall_anatomical_bank import OUT
from experiments.salvage_goofy_fall import dump, sha


def main():
    reports=json.loads((OUT/'report.json').read_text())
    baseline=json.loads((FIRST/'report.json').read_text())
    protocol=json.loads((FIRST/'protocol.json').read_text())
    for name,h in protocol['input_hashes'].items():assert sha(Path(name))==h,name
    panels=[]; metrics={}
    for i,a in enumerate([0,60,120,180,240]):
        v=reports[f'v{a}']; b=baseline[f'v{a}']
        control=[r for r in v['control'] if r['status']=='proposal']
        metrics[f'v{a}']=dict(first_proposals=b['proposals'],bank_proposals=v['proposals'],
                            first_far_arm=b['far_arm_proposals'],bank_far_arm=v['far_arm_proposals'],
                            first_control_proposals=b['controls']['affine_recolor']['proposals'],
                            bank_control_proposals=len(control),bank_control_precision=v['control_precision'])
        if i==0:continue
        image=read_frames(VIEWS/'outputs'/f'000000_v{i:03d}.mp4')[0]
        arm=[r for r in v['rows'] if r['name'] in ['R_shoulder','R_elbow','R_hand']]
        p=overlay(image,arm,f'+{a} degrees: far arm proposals')
        cv2.rectangle(p,(0,544),(576,576),(28,25,25),-1)
        cv2.putText(p,'Green: proposal | Red: rejected | Side inferred',(9,565),cv2.FONT_HERSHEY_SIMPLEX,.49,(255,255,255),1,cv2.LINE_AA)
        panels.append(p)
    cv2.imwrite(str(OUT/'far_arm_preflight.jpg'),np.concatenate([np.concatenate(panels[:2],axis=1),np.concatenate(panels[2:],axis=1)],axis=0))
    complete=sum(set(v['far_arm_proposals'])=={'R_shoulder','R_elbow','R_hand'} for v in reports.values())
    first_ctrl=[r for v in baseline.values() for r in v['controls']['affine_recolor']['rows'] if r['status']=='proposal']
    bank_ctrl=[r for v in reports.values() for r in v['control'] if r['status']=='proposal']
    comparison=dict(per_view=metrics,eligible_rest_landmarks=48,
                    first_total_proposals=sum(v['proposals'] for v in baseline.values()),
                    bank_total_proposals=sum(v['proposals'] for v in reports.values()),
                    first_control_proposals=len(first_ctrl),bank_control_proposals=len(bank_ctrl),
                    first_control_error_median_px=float(np.median([r['error_px'] for r in first_ctrl])),
                    bank_control_error_median_px=float(np.median([r['error_px'] for r in bank_ctrl])),
                    complete_far_arm_views=complete,required_complete_far_arm_views=2,
                    initial_coverage_gate='failed' if complete<2 else 'needs_visual_review')
    dump(OUT/'comparison.json',comparison)
    paths=[FIRST/'protocol.json',FIRST/'report.json',OUT/'protocol.json',OUT/'report.json',OUT/'comparison.json',
           OUT/'initial_matches.jpg',OUT/'control_matches.jpg',OUT/'far_arm_preflight.jpg',FIRST/'model.json']
    dump(OUT/'workflow_review.json',dict(
        reviewer='Codex',user_acceptance=False,path='novel-motion video reconstruction',
        stage='source and visibility / anatomical correspondence preflight',
        status='rejected_for_reconstruction_constraints',technical='initial_coverage_gate_failed',
        finding='Homologous descriptors propose the far hand in all four additional views; no view has a complete accepted arm chain.',
        visual='Initial-frame overlays show green far-hand proposals on the hand silhouettes in all four generated views. Rest-camera side labels remain inferred. Coarse surface locations cannot establish joint centers or exact material-point identity.',
        regression='Total generated proposals fell from 20 to 18; transformed-control coverage fell from 30/48 to 28/48. Do not replace the first method or shared defaults.',
        observed='Rendered controls have known transformed landmark locations. All accepted recolor controls are within 28.8 pixels, but missing matches are retained.',
        inferred='Generated views, requested camera angles, rest-pose alignment, anatomical side and donor transfer.',
        unknown='Temporal tracking, occlusion at impact, cross-view camera calibration, internal joints, true far-arm 3D motion.',
        temporal_tracking='not_run_initial_gate_failed',camera_fit='not_run',motion_reconstruction='not_run',
        skeleton_contacts_deformation_ending_export_engine='not_checked_no_new_animation',
        rig='Reused conditioned SkinTokens, still unqualified; previous rejected motion/skin evidence unchanged.',
        services='Local DINOv2 on Apple MPS; read-only RunPod status. No new paid GPU inference, CoTracker, fal, SkinTokens or R-DMesh.',
        next_step='Develop explicit limb-chain/keypoint supervision and test on known rendered poses; individual patch matches are insufficient. Do not pass these coarse region seeds to the existing vertex-track IK interface.',
        hashes={str(p):sha(p) for p in paths}))
    print(json.dumps(comparison,indent=2))


if __name__=='__main__':main()
