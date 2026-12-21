"""Compare learned and existing binding on the same conditioned output skeleton."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from animagic import bvh
from animagic.rig import load_rig
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.reference_motion import retarget, CyclicExemplar
from animagic.character_profile import probe_poses
from animagic.stages.contact_cleanup import fk
from animagic.stages.cleanup import motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.rig_quality import pose_sheet
from animagic.stages.motion_quality import sha256
from experiments.skintokens_correspondence import correspondence
from experiments.conditioned_binding_audit import corner_rows, audit_joints
from experiments.skintokens_seams import seam_surface
from experiments.pose_weight_compression import truncate
from experiments.evaluate_skintokens_seams import coincidence, patch_skin, compare_surface
from experiments.evaluate_salvage_skintokens import strain_metrics, dump

OUT = Path('experiments/out/salvage_skintokens_conditioned')
SOURCE = Path('experiments/out/salvage_direct_run/heat_islands')
PREVIOUS = Path('experiments/out/salvage_skintokens')
ACTION = Path('experiments/out/salvage_run_control/reference/source_motion.npz')


def save_rig(path, rig):
    np.savez_compressed(path, **{k: getattr(rig, k) for k in ['verts_world', 'verts_arm', 'faces', 'weights', 'heads', 'tails', 'rest_rot', 'parents', 'arm_world']},
                        bone_names=np.str_(json.dumps(rig.bone_names)), objects=np.str_(json.dumps(rig.objects)))


def main():
    s = Settings()
    for name in ['raw_native', 'local_transfer']:
        folder = OUT/name; folder.mkdir(exist_ok=True)
        run_script(s, 'export_rig_data', input=str(OUT/(name+'.glb')), out=str(folder/'rig_data.npz'), log_path=folder/'extract.log')
    raw = dict(np.load(OUT/'prediction_raw.npz'))
    cond = dict(np.load(OUT/'conditioned_input.npz')); evidence = json.loads((OUT/'conditioning.json').read_text())
    if not evidence['output_preserves_conditioning'] or not evidence['actual_generation_receives_loaded_skeleton']:
        raise RuntimeError('Conditioning not verified')
    source = load_rig(SOURCE/'rig_data.npz'); exported = load_rig(OUT/'local_transfer/rig_data.npz')
    sums = raw['skin'].sum(1)
    if not np.isfinite(raw['skin']).all() or np.any(raw['skin'] < 0) or np.any(sums <= 0): raise ValueError('Invalid raw binding')
    normalized = raw['skin']/sums[:, None]
    aligned, export_rows, columns, geometry = correspondence(raw, exported)
    source_rows, source_geometry = corner_rows(source.verts_world, source.faces, aligned, raw['faces'], source.diag*1e-6)
    # Recover the similarity used by native-to-original-scale transfer. Check the
    # pre-token source skeleton separately from the decoded (quantized) skeleton.
    a = raw['joints'][columns]; target = exported.arm_to_world(exported.heads)
    am, bm = a.mean(0), target.mean(0); u, _, vt = np.linalg.svd((a-am).T@(target-bm)); Q = vt.T@u.T
    scale = np.sum(((a-am)@Q.T)*(target-bm))/np.sum((a-am)**2)
    cond_world = (cond['joints']-am)@Q.T*scale+bm
    names = cond['joint_names'].tolist()
    old_columns, joints = audit_joints(source.bone_names, source.heads, source.parents, names, cond_world, cond['parents'], tolerance=source.diag*.01)
    joints.update(tolerance_pct_diag=1., interpretation='Allows bounded upstream coordinate quantization; numeric drift is reported, not called exact source preservation.',
                  output_vs_original_peak_pct_diag=float(np.linalg.norm(((raw['joints']-am)@Q.T*scale+bm)-source.heads[old_columns], axis=1).max()/source.diag*100))
    existing = source.weights[source_rows][:, old_columns][:, columns]
    discarded = 1-existing.sum(1)
    if abs(discarded).max() > 1e-5: raise RuntimeError('Preprocessing dropped weighted source joints')
    existing /= existing.sum(1, keepdims=True)
    ref = replace(exported, verts_world=aligned, verts_arm=exported.world_to_arm(aligned), faces=raw['faces'],
                  weights=normalized[:, columns], objects=[{'name': 'prediction_surface', 'v_offset': 0, 'v_count': len(aligned)}])
    semantic_names = [names[i] for i in columns]; adapter = replace(ref, bone_names=semantic_names)
    save_rig(OUT/'evaluation_reference.npz', ref)
    dump(OUT/'semantic_map.json', dict(zip(ref.bone_names, semantic_names)))
    np.save(OUT/'export_rows.npy', export_rows); np.save(OUT/'source_rows.npy', source_rows)
    mapping = json.loads(Path('profiles/salvage-direct-soldier-run.json').read_text())
    mapping['bones'] = {k: v for k, v in mapping['bones'].items() if k in semantic_names}
    local, root, retarget_report = retarget(adapter, dict(np.load(ACTION)), mapping['bones'], mapping['segments'], mapping['left_hips'])
    np.savez_compressed(OUT/'exemplar.npz', local=local, root=root, period_frames=np.load(ACTION)['period_frames'], bone_names=np.array(ref.bone_names))
    local, root = CyclicExemplar(OUT/'exemplar.npz', ref).sample(85, 42, 0)
    R, t = fk(ref, local, root); lows = []
    for side, sign in [('L', 1), ('R', -1)]:
        foot = semantic_names.index(side+'_Foot'); ids = (sign*ref.verts_arm[:, 0]>0)&(ref.verts_arm[:, 2]<=.06)
        v = np.einsum('tij,vj->tvi', R[:, foot], ref.verts_arm[ids]-ref.heads[foot])+t[:, foot, None]+ref.heads[foot]
        lows.append(v[:, :, 2].min())
    root[:, 2] -= min(lows); R, t = fk(ref, local, root)
    np.savez_compressed(OUT/'motion.npz', R=R, t=t, fps=60., bone_names=np.array(ref.bone_names))
    bvh.write(build_bvh(ref, R, t, 60.), OUT/'motion.bvh')
    profile = {'version': 1, 'chains': [{'name': side+'_'+limb, 'bones': [side+'_'+n for n in chain], 'axis': [1,0,0] if limb=='leg' else [0,0,1]}
        for side in ['L', 'R'] for limb, chain in [('leg', ['Thigh','Calf','Foot']), ('arm', ['Upperarm','Forearm','Hand'])]]}
    pl, pnames = probe_poses(adapter, profile); pR, pt = fk(ref, pl, np.zeros((len(pl), 3)))
    np.savez_compressed(OUT/'probes.npz', R=pR, t=pt, names=pnames)
    # Bring the previously frozen geometric masks over through the original mesh.
    previous = load_rig(PREVIOUS/'evaluation_reference.npz')
    previous_rows, _ = corner_rows(previous.verts_world, previous.faces, aligned, raw['faces'], ref.diag*1e-6)
    regions = {k: v[previous_rows] for k, v in dict(np.load(PREVIOUS/'regions.npz')).items()}
    np.savez_compressed(OUT/'regions.npz', **regions)
    surface, topology = seam_surface(raw['vertices'], raw['faces'], normalized)
    inverse = surface['render_to_surface']; groups = [np.flatnonzero(inverse==i) for i in np.flatnonzero(np.bincount(inverse)>1)]
    report = {'conditioning': evidence, 'joint_audit': joints, 'geometry': geometry, 'source_geometry': source_geometry,
        'raw_row_sums': {'min':float(sums.min()), 'max':float(sums.max())}, 'retarget': retarget_report, 'surface': topology,
        'scope': 'Same decoded conditioned skeleton, geometry, source action, independent poses and frozen regions for existing-binding and learned-binding controls. No repairs. Source bind is not ground truth. Older 52-joint result is context only.',
        'input_hashes': {str(p):sha256(p) for p in [OUT/'prediction_raw.npz', OUT/'conditioned_input.npz', SOURCE/'rig_data.npz', ACTION, PREVIOUS/'regions.npz', Path(__file__)]}, 'variants': {}}
    dump(OUT/'evaluation_protocol.json', {k:v for k,v in report.items() if k!='variants'})
    for name, weights in [('existing_dense', existing), ('conditioned_dense', ref.weights),
                          ('existing_top4', truncate(existing)), ('conditioned_top4', truncate(ref.weights))]:
        folder = OUT/name; folder.mkdir(exist_ok=True); rig = replace(ref, weights=weights)
        save_rig(folder/'rig_data.npz', rig)
        v = motion_vertices(rig, R, t); pv = motion_vertices(rig, pR, pt)
        np.savez_compressed(folder/'evaluated.npz', verts=v, probe_verts=pv, fps=60.)
        entry = {'run': strain_metrics(rig, v, regions), 'probes': strain_metrics(rig, pv, regions),
                 'seams_run': coincidence(weights, v, groups, rig.diag), 'seams_probes': coincidence(weights, pv, groups, rig.diag)}
        for key, cache, ids, labels in [('run',v,[0,7,14,21,28,35],['run '+str(i) for i in [0,7,14,21,28,35]]),
                ('probe',pv,[0,2,4,7,9,12,14,17,19],[str(pnames[i]) for i in [0,2,4,7,9,12,14,17,19]])]:
            pose_sheet(rig, {'verts':cache[ids], 'names':labels, 'front':np.array([0,-1,0])}, folder/(key+'_sheet.png'))
        if name.endswith('top4'):
            patch_skin(OUT/'local_transfer.glb', folder/'rigged.glb', exported, weights[export_rows])
            entry['surface_preservation'] = compare_surface(OUT/'local_transfer.glb', folder/'rigged.glb')
        report['variants'][name] = entry
        print(name, 'run', entry['run']['whole']['peak_pct'], 'probes', entry['probes']['whole']['peak_pct'], flush=True)
        dump(OUT/'evaluation.json', report)
    report['status'] = 'needs_review'; dump(OUT/'evaluation.json', report)


if __name__ == '__main__': main()
