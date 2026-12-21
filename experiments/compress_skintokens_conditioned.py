"""One held-out test of the existing pose-aware codec on saved conditioned weights."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from animagic.rig import load_rig
from animagic.stages.contact_cleanup import fk
from animagic.stages.cleanup import motion_vertices
from animagic.stages.motion_quality import sha256
from animagic.stages.rig_quality import pose_sheet
from experiments.evaluate_skintokens_conditioned import OUT, save_rig
from experiments.evaluate_salvage_skintokens import strain_metrics, dump
from experiments.evaluate_skintokens_seams import coincidence, patch_skin, compare_surface
from experiments.pose_weight_compression import compress
from experiments.skintokens_seams import seam_surface


def main():
    folder = OUT/'conditioned_fit4'; folder.mkdir(exist_ok=True)
    ref = load_rig(OUT/'evaluation_reference.npz')
    inputs = [OUT/n for n in ['prediction_raw.npz', 'evaluation_reference.npz',
        'motion.npz', 'probes.npz', 'regions.npz', 'export_rows.npy', 'local_transfer.glb']]
    protocol = {'input_hashes': {str(p):sha256(p) for p in inputs},
        'codec_sha256': sha256('experiments/pose_weight_compression.py'),
        'script_sha256': sha256(__file__), 'new_predictions': 0,
        'hypothesis': 'Existing top-eight-to-four pose-fidelity compressor preserves conditioned dense binding better than truncation.',
        'calibration': 'Neutral plus each of 22 bones independently rotated +/-20 degrees around each of three axes (133 generic poses).',
        'held_out': 'Saved run and independent challenge poses. Frozen skeleton, regions, timing and source vertices. No motion fitting, weight smoothing or parameter search.',
        'acceptance': 'Report run/probe peak and regional strain regressions as well as dense fidelity; a global error improvement alone does not qualify the bind.'}
    pp = folder/'protocol.json'
    if pp.exists() and json.loads(pp.read_text()) != protocol:
        raise RuntimeError('Frozen compression trial changed')
    dump(pp, protocol)
    raw = np.load(OUT/'prediction_raw.npz')
    surface, topology = seam_surface(raw['vertices'], raw['faces'], ref.weights)
    inverse = surface['render_to_surface']
    cp = folder/'calibration.npz'
    if not cp.exists():
        local = np.zeros((1+ref.n_bones*6, ref.n_bones, 3)); i = 1
        for b in range(ref.n_bones):
            for axis in range(3):
                for sign in [-1,1]:
                    local[i,b,axis] = np.deg2rad(20)*sign; i += 1
        R,t = fk(ref,local,np.zeros((len(local),3)))
        np.savez_compressed(cp,R=R,t=t)
    cal = np.load(cp); wp = folder/'weights.npz'
    if not wp.exists():
        weights, report = compress(ref.verts_arm,ref.heads,ref.weights,cal['R'],cal['t'],inverse)
        np.savez_compressed(wp,weights=weights)
        report.update(calibration_sha256=sha256(cp), protocol_sha256=sha256(pp))
        dump(folder/'compression.json',report)
    w = np.load(wp)['weights']; rig = replace(ref,weights=w)
    save_rig(folder/'rig_data.npz',rig)
    motion = np.load(OUT/'motion.npz'); probes = np.load(OUT/'probes.npz')
    regions = dict(np.load(OUT/'regions.npz')); dense = np.load(OUT/'conditioned_dense/evaluated.npz')
    v = motion_vertices(rig,motion['R'],motion['t']); pv = motion_vertices(rig,probes['R'],probes['t'])
    np.savez_compressed(folder/'evaluated.npz',verts=v,probe_verts=pv,fps=60.)
    groups = [np.flatnonzero(inverse==i) for i in np.flatnonzero(np.bincount(inverse)>1)]
    report = {'protocol_sha256':sha256(pp),'topology':topology,'status':'needs_review',
        'run':strain_metrics(rig,v,regions),'probes':strain_metrics(rig,pv,regions),
        'seams_run':coincidence(w,v,groups,rig.diag),'seams_probes':coincidence(w,pv,groups,rig.diag)}
    for key,cache,ids in [('verts',v,[0,7,14,21,28,35]),('probe_verts',pv,[0,2,4,7,9,12,14,17,19])]:
        delta = np.linalg.norm(cache-dense[key],axis=-1)/rig.diag*100
        report[key+'_dense_error_pct_diag'] = {'peak':float(delta.max()),'rms':float(np.sqrt(np.mean(delta**2))),'p95':float(np.percentile(delta,95))}
        pose_sheet(rig,{'verts':cache[ids],'names':[str(i) for i in ids],'front':np.array([0,-1,0])},folder/(key+'_sheet.png'))
    exported = load_rig(OUT/'local_transfer/rig_data.npz'); rows = np.load(OUT/'export_rows.npy')
    patch_skin(OUT/'local_transfer.glb',folder/'rigged.glb',exported,w[rows])
    report['surface'] = compare_surface(OUT/'local_transfer.glb',folder/'rigged.glb')
    dump(folder/'evaluation.json',report)
    print(json.dumps({k:report[k] for k in ['run','probes','verts_dense_error_pct_diag','probe_verts_dense_error_pct_diag']},indent=2),flush=True)


if __name__ == '__main__': main()
