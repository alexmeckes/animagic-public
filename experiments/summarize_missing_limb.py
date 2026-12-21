"""Matched-window evaluation and reference foot trajectories for the frozen trial."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from animagic import vcache
from animagic.ground_truth import align_vertices
from animagic.rig import load_rig
from animagic.stages.rig_quality import limb_groups
from animagic.stages.motion_quality import evaluate_mesh
from experiments.exp_missing_limb import OUT, dump


def main():
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout='constrained')
    summary = []
    for row, case in enumerate(['walk', 'run', 'biped']):
        folder = OUT/case; report = json.loads((folder/'result.json').read_text())
        char, action = ('pear', 'preset:biped:walk.001') if case == 'biped' else ('fox', case)
        rig = load_rig(f'runs/{char}/rig/rig_data.npz')
        src = Path(f'runs/{char}/validate/{action}_side_high_tracking_shared')
        source = src/'gt_rig_data.npz' if char == 'pear' else Path('experiments/out/sv4d_fox/source_rig.npz')
        truth, _ = align_vertices(rig, load_rig(source), vcache.load(src/'gt_verts.npz')['verts'])
        bones = [rig.bone_names.index(n) for n in report['protocol']['target_bones']]
        group = next(g for g in limb_groups(rig) if g['root'] == bones[0])
        affected = rig.weights[:, bones].sum(1) > 1e-6
        diag = float(np.linalg.norm(np.ptp(rig.verts_world, axis=0)))
        frames = np.arange(*report['protocol']['gap']); fps = report['protocol']['fps']
        caches = {label:vcache.load(folder/f'{label}_bake.npz')['verts'] for label in ['observed','gap','gap_prior']}
        entry = {'case':case, 'target':report['protocol']['target_bones'][0],
                 'gap_seconds':[float(frames[0]/fps),float((frames[-1]+1)/fps)],
                 'prior':report['priors']['gap'], 'matched_gap_scores':{}}
        for label, vertices in caches.items():
            errors = np.linalg.norm(vertices[frames]-truth[frames],axis=-1)/diag*100
            entry['matched_gap_scores'][label] = {'target_error_pct_diag':float(errors[:,affected].mean()),
                'unaffected_error_pct_diag':float(errors[:,~affected].mean())}
        delta = np.linalg.norm(caches['gap_prior']-caches['gap'],axis=-1)
        outside = np.ones(len(truth),bool);outside[frames]=False
        entry['max_unaffected_vertex_change'] = float(delta[:,~affected].max())
        entry['max_change_outside_withheld_interval'] = float(delta[outside].max())
        quality = {label:json.loads((folder/f'{label}_quality.json').read_text()) for label in ['gap','gap_prior']}
        entry['quality_comparison'] = {}
        for label, q in quality.items():
            entry['quality_comparison'][label] = {'status':q['status'],
                'floor_peak_pct_diag':q['checks']['ground_penetration']['peak'],
                'acceleration_peak_pct_diag_s2':q['checks']['abrupt_acceleration_pct_diag_per_second2']['peak'],
                'paw_strain_peaks_pct':[p['checks']['edge_strain_pct']['peak'] for p in q['paws']],
                'support_frame_counts':[len(p['support_frames']) for p in q['paws']]}
        entry['decision'] = 'Not promoted: preliminary single-pass fidelity result; contact-aware integration and shared two-pass/cleanup regression remain untested.'
        summary.append(entry)
        times = np.arange(len(truth))/fps
        camera_data = json.loads(Path(f'runs/{char}/rig/turnaround/cameras.json').read_text())
        front = np.asarray(camera_data['front']);front = front/np.linalg.norm(front)
        for label, vertices, colour in [('Reference',truth,'#253442'),('Hidden limb / solver',caches['gap'],'#c65a31'),('Periodic prior',caches['gap_prior'],'#167ea4')]:
            foot = vertices[:,group['distal']].mean(1)
            for col, data in enumerate([foot@front,foot[:,2]]):
                axes[row,col].plot(times,data/diag*100,label=label,color=colour,linewidth=1.7)
        for col, title in enumerate(['foot forward position','foot height']):
            ax=axes[row,col];ax.axvspan(frames[0]/fps,(frames[-1]+1)/fps,color='#d9b754',alpha=.17)
            ax.set_title(f'{case.capitalize()} — {title}',loc='left',fontsize=11)
            ax.set_xlabel('Seconds');ax.set_ylabel('% of rest-mesh diagonal');ax.grid(alpha=.15)
            ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(fontsize=8,loc='upper right')
    fig.suptitle('Missing-limb trial · shaded interval withheld from the solver',fontsize=15)
    fig.savefig(OUT/'foot_trajectories.png',dpi=150)
    dump(OUT/'summary.json',{'status':'experimental_not_promoted','cases':summary})
    print(json.dumps([{k:v for k,v in x.items() if k in ['case','matched_gap_scores','max_unaffected_vertex_change','max_change_outside_withheld_interval']} for x in summary],indent=2))


if __name__ == '__main__': main()
