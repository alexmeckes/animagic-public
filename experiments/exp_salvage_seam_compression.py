"""Seam-aware postprocessing and calibrated compression on one saved prediction."""
import argparse,json
from dataclasses import replace
from pathlib import Path
import numpy as np
from animagic.rig import load_rig
from animagic.stages.contact_cleanup import fk
from animagic.stages.cleanup import motion_vertices
from animagic.stages.rig_quality import pose_sheet
from animagic.stages.motion_quality import sha256
from experiments.pose_weight_compression import compress,truncate
from experiments.evaluate_salvage_skintokens import strain_metrics,dump
from experiments.evaluate_skintokens_seams import coincidence,patch_skin,compare_surface

BASE=Path('experiments/out/salvage_skintokens');OUT=Path('experiments/out/salvage_skintokens_seams')


def main(raw_only=False):
    OUT.mkdir(exist_ok=True);ref=load_rig(BASE/'evaluation_reference.npz');surface=np.load(OUT/'surface.npz');inverse=surface['render_to_surface']
    inputs=[BASE/n for n in ['prediction_raw.npz','prediction_post.npz','evaluation_reference.npz','motion.npz','probes.npz','regions.npz']]+[OUT/'surface.npz']
    protocol={'input_hashes':{str(p):sha256(p) for p in inputs},'new_predictions':0,'motion_path':'saved direct source run, unchanged',
        'calibration':'Neutral plus each of 52 bones rotated independently +/-20 degrees around three armature axes. Generic codec fidelity tests, not anatomical motion certification.',
        'evaluation':'Saved run and all 21 challenge poses are held out from compression. Identical regions, poses, skeleton, floor and timing for every variant.',
        'budget':'One seam-aware postprocess, one exhaustive top-eight-to-four support search per raw/seam vertex; no resampling or hyperparameter sweep.',
        'compression_script_sha256':sha256('experiments/pose_weight_compression.py')}
    proto=OUT/'trial_protocol.json'
    if proto.exists() and json.loads(proto.read_text())!=protocol:raise RuntimeError('Frozen trial protocol changed')
    dump(proto,protocol)
    cp=OUT/'calibration.npz'
    if not cp.exists():
        local=np.zeros((1+ref.n_bones*6,ref.n_bones,3));i=1
        for b in range(ref.n_bones):
            for axis in range(3):
                for sign in [-1,1]:local[i,b,axis]=np.deg2rad(20)*sign;i+=1
        R,t=fk(ref,local,np.zeros((len(local),3)));np.savez_compressed(cp,R=R,t=t,bone_names=np.array(ref.bone_names))
    cal=np.load(cp);sources={'raw':ref.weights}
    if not raw_only:
        seam=np.load(OUT/'prediction_seam.npz')['skin'];columns=[int(n[5:]) for n in ref.bone_names];sources['seam']=seam[:,columns]
    for name,w in sources.items():
        path=OUT/(name+'_fit4_weights.npz')
        if not path.exists():
            packed,report=compress(ref.verts_arm,ref.heads,w,cal['R'],cal['t'],inverse)
            np.savez_compressed(path,weights=packed);report.update(calibration_sha256=sha256(cp),input_weight_sha256=__import__('hashlib').sha256(w.tobytes()).hexdigest(),protocol_sha256=sha256(proto))
            dump(OUT/(name+'_compression.json'),report);print(name,report,flush=True)
    if raw_only:return
    m=np.load(BASE/'motion.npz');p=np.load(BASE/'probes.npz');regions=dict(np.load(BASE/'regions.npz'));names=p['names'];groups=[np.flatnonzero(inverse==i) for i in np.flatnonzero(np.bincount(inverse)>1)]
    variants={'raw_fit4':np.load(OUT/'raw_fit4_weights.npz')['weights'],'seam_dense':sources['seam'],'seam_top4':truncate(sources['seam']),'seam_fit4':np.load(OUT/'seam_fit4_weights.npz')['weights']}
    exported=load_rig(BASE/'raw_transfer/rig_data.npz');rows=np.load(BASE/'raw_transfer/prediction_rows.npy');result={'protocol_sha256':sha256(proto),'variants':{},'remote':json.loads((OUT/'result.json').read_text())}
    dense={'raw':np.load(BASE/'raw_dense/evaluated.npz')}
    for name,w in variants.items():
        folder=OUT/name;folder.mkdir(exist_ok=True);rig=replace(ref,weights=w);v=motion_vertices(rig,m['R'],m['t']);pv=motion_vertices(rig,p['R'],p['t'])
        np.savez_compressed(folder/'evaluated.npz',verts=v,probe_verts=pv,fps=60.)
        data=dict(np.load(BASE/'evaluation_reference.npz'));data['weights']=w;np.savez_compressed(folder/'rig_data.npz',**data)
        entry={'run':strain_metrics(rig,v,regions),'probes':strain_metrics(rig,pv,regions),'seams_run':coincidence(w,v,groups,rig.diag),'seams_probes':coincidence(w,pv,groups,rig.diag)}
        if name=='seam_dense':dense['seam']={'verts':v,'probe_verts':pv}
        else:
            target=dense[name.split('_')[0]]
            for key,actual in [('verts',v),('probe_verts',pv)]:
                delta=np.linalg.norm(actual-target[key],axis=-1)/rig.diag*100
                entry[key+'_dense_error_pct_diag']={'peak':float(delta.max()),'rms':float(np.sqrt(np.mean(delta**2))),'p95':float(np.percentile(delta,95))}
            patch_skin(BASE/'raw_transfer.glb',folder/'rigged.glb',exported,w[rows]);entry['surface']=compare_surface(BASE/'raw_transfer.glb',folder/'rigged.glb')
        pose_sheet(rig,{'verts':v[[0,7,14,21,28,35]],'names':['run '+str(i) for i in [0,7,14,21,28,35]],'front':np.array([0,-1,0])},folder/'run_sheet.png')
        ids=[0,2,4,7,9,12,14,17,19];pose_sheet(rig,{'verts':pv[ids],'names':[str(names[i]) for i in ids],'front':np.array([0,-1,0])},folder/'probe_sheet.png')
        result['variants'][name]=entry;dump(OUT/'evaluation.json',result);print(name,'run',entry['run']['whole']['peak_pct'],'probes',entry['probes']['whole']['peak_pct'],'seam gap',entry['seams_run']['max_probe_separation_pct_diag'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--raw-only',action='store_true');main(**vars(parser.parse_args()))
