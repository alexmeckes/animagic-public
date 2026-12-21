"""Frozen-input, split, regional and raw-output checks for the memory experiment."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_mocapanything_memory import OUT,PREVIOUS,BASE,RIG,sha,dump
from animagic.rig import load_rig


def main():
    rig=load_rig(RIG);split=json.loads((OUT/'split_audit.json').read_text())['rows']
    groups=dict(held_out_articulations=[i for i,r in enumerate(split) if r['held_out_articulation']],
        held_out_orientations=[i for i,r in enumerate(split) if r['held_out_root_orientation']],neutral_diagnostics=[0,6],all=list(range(12)))
    regions=dict(all=list(range(rig.n_bones)),torso_head=[0,9,10,11,16,17],left_arm=[12,13,14,15],right_arm=[18,19,20,21],left_leg=[1,2,3,4],right_leg=[5,6,7,8])
    comparison={}
    for kind,file in [('exact_joints','oracle.npz'),('predicted_joints','predicted_controls.npz')]:
        z=np.load(OUT/file);assert all(np.isfinite(z[k]).all() for k in z.files)
        a=np.linalg.norm(z['before']-z['truth'][:,None],axis=-1);b=np.linalg.norm(z['after']-z['truth'][:,None],axis=-1)
        def group(ids):
            return dict(before=float(a[ids].mean()),after=float(b[ids].mean()),relative_improvement=float(1-b[ids].mean()/a[ids].mean()),
                before_p95=float(np.percentile(a[ids],95)),after_p95=float(np.percentile(b[ids],95)),
                regions={n:dict(before=float(a[ids][:,:,j].mean()),after=float(b[ids][:,:,j].mean()),regressed=bool(b[ids][:,:,j].mean()>a[ids][:,:,j].mean())) for n,j in regions.items()})
        comparison[kind]=dict(groups={name:group(ids) for name,ids in groups.items()},
            cases=[dict(view=r['view'],pose=r['pose'],before=float(a[k].mean()),after=float(b[k].mean()),regressed=bool(b[k].mean()>a[k].mean()),
                        regions={n:dict(before=float(a[k,:,j].mean()),after=float(b[k,:,j].mean())) for n,j in regions.items()}) for k,r in enumerate(split)])
    old=np.load(PREVIOUS/'candidate/converted.npz');new=np.load(OUT/'converted.npz');lib=np.load(OUT/'library.npz')
    error=np.linalg.norm(new['world_fk']-new['world_pose'],axis=-1);olderror=np.linalg.norm(old['world_fk']-old['world_pose'],axis=-1)
    lengths=np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]],axis=-1)
    fk_length_error=float(abs(np.linalg.norm(new['world_fk'][:,1:]-new['world_fk'][:,rig.parents[1:]],axis=-1)-lengths).max())
    assert fk_length_error<1e-6
    comparison['fall']=dict(before_internal_disagreement=float(olderror.mean()),after_internal_disagreement=float(error.mean()),
        regions_internal_disagreement={n:dict(before=float(olderror[:,j].mean()),after=float(error[:,j].mean())) for n,j in regions.items()},
        fk_change_mean=float(np.linalg.norm(new['world_fk']-old['world_fk'],axis=-1).mean()),
        fk_length_max_error=fk_length_error,
        fk_acceleration_before=float(np.linalg.norm(np.diff(old['world_fk'],n=2,axis=0)*12.8**2,axis=-1).mean()),
        fk_acceleration_after=float(np.linalg.norm(np.diff(new['world_fk'],n=2,axis=0)*12.8**2,axis=-1).mean()),
        limitation='No known 3D fall target. Agreement to model joints, acceleration and length checks do not establish source fidelity or contacts.')
    dump('comparison_metrics.json',comparison)
    a=np.load(PREVIOUS/'candidate/fall_batch.npz');b=np.load(OUT/'fall_batch.npz')
    changed=[k for k in a.files if not np.array_equal(a[k],b[k])];assert set(changed)=={'memory_pose','memory_rot6d'}
    assert b['memory_pose'].shape==(17,150,3) and b['memory_rot6d'].shape==(17,150,6)
    assert np.allclose(b['memory_pose'][0],a['memory_pose'][0],atol=1e-7)
    assert np.allclose(b['memory_rot6d'][0],a['memory_rot6d'][0],atol=1e-7)
    for key in ['memory_pose','memory_rot6d']:assert not np.count_nonzero(b[key][:,rig.n_bones:])
    protocol=json.loads((OUT/'protocol.json').read_text());assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
    metrics=json.loads((OUT/'prediction_execution.json').read_text());assert metrics['raw_video_joint_max_change']<1e-6
    assert metrics['actual_memory_entries']==[17]*12+[1,17]
    assert json.loads((OUT/'oracle_execution.json').read_text())['actual_memory_entries']==[1]*12+[17]*12
    assert all(r['min_memory_joint_mpjpe']>1e-3 for r in split if r['held_out_articulation'])
    assert all(r['min_memory_root_geodesic_deg']>1 for r in split if r['held_out_root_orientation'])
    render=json.loads((OUT/'render_audit.json').read_text());assert max(r['blender_joint_max_error'] for r in render['checks'])<1e-5
    for file in ['converted.npz','raw_prediction.npz','library.npz']:
        z=np.load(OUT/file)
        for k in z.files:
            if z[k].dtype.kind in 'fci':assert np.isfinite(z[k]).all()
    previews={}
    for name in ['fall_comparison.mp4','fall_comparison_slow.mp4']:
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=duration,r_frame_rate,nb_read_frames','-of','json',str(OUT/name)]))['streams'][0]
        if name=='fall_comparison.mp4':assert info['nb_read_frames']=='64' and float(info['duration'])==5.
        previews[name]=info
    dump('validation.json',dict(technical_status='passed',frozen_hashes_unchanged=True,changed_fall_batch_fields=changed,
         padded_memory_valid=True,evaluation_exclusions_verified=True,actual_memory_encoder_counts_verified=True,
         calibration_blender_head_max_error=max(r['blender_joint_max_error'] for r in render['checks']),
         image_to_joint_output_max_change=metrics['raw_video_joint_max_change'],previews=previews,
         limitation='Technical pass; visual motion and skin delivery not approved'))
    for kind in ['exact_joints','predicted_joints']:
        print(kind,json.dumps({n:{k:v for k,v in row.items() if k!='regions'} for n,row in comparison[kind]['groups'].items()},indent=2))
        print('Regressions:',[(r['view'],r['pose']) for r in comparison[kind]['cases'] if r['regressed']])
    print('Fall',json.dumps(comparison['fall'],indent=2))


if __name__=='__main__':main()
