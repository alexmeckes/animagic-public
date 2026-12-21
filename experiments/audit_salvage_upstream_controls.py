"""Saved-output metrics and technical validation; never runs inference."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_mocapanything_upstream_controls import OUT,BASE,RIG,LABELS,VIEWS,sha,dump
from animagic.rig import load_rig


def main():
    rig=load_rig(RIG);a=np.load(OUT/'baseline/controls.npz');b=np.load(OUT/'candidate/controls.npz')
    regions=dict(all=list(range(rig.n_bones)),torso_head=[0,9,10,11,16,17],left_arm=[12,13,14,15],right_arm=[18,19,20,21],left_leg=[1,2,3,4],right_leg=[5,6,7,8])
    target=a['truth'][:,None]
    def measure(p):
        error=np.linalg.norm(p-target,axis=-1)
        return dict(mean=float(error.mean()),p95=float(np.percentile(error,95)),
            per_pose=error.mean((1,2)).tolist(),
            regions={name:float(error[:,:,ids].mean()) for name,ids in regions.items()},
            per_pose_regions={f'{view}/{label}':{name:float(error[vi*6+pi,:,ids].mean()) for name,ids in regions.items()} for vi,view in enumerate(VIEWS) for pi,label in enumerate(LABELS)},
            identical_image_joint_std_mean=float(p.std(axis=1).mean()))
    metrics={name:measure(p) for name,p in [('baseline_position',a['position']),('candidate_position',b['position']),('baseline_fk',a['fk']),('candidate_fk',b['fk']),('baseline_exact_pose_to_fk',a['oracle_fk'])]}
    metrics['position_relative_improvement']=1-metrics['candidate_position']['mean']/metrics['baseline_position']['mean']
    metrics['fk_relative_improvement']=1-metrics['candidate_fk']['mean']/metrics['baseline_fk']['mean']
    metrics['position_regressing_cases']=[f'{VIEWS[k//6]}/{LABELS[k%6]}' for k,(x,y) in enumerate(zip(metrics['baseline_position']['per_pose'],metrics['candidate_position']['per_pose'])) if y>x]
    metrics['fk_regressing_cases']=[f'{VIEWS[k//6]}/{LABELS[k%6]}' for k,(x,y) in enumerate(zip(metrics['baseline_fk']['per_pose'],metrics['candidate_fk']['per_pose'])) if y>x]
    metrics['scope']='All control errors are against exact rendered skeleton joints. Views of the same six static poses are not independent dynamic benchmarks.'
    dump('control_comparison.json',metrics)
    old=np.load(BASE/'converted.npz');new=np.load(OUT/'candidate/converted.npz');A=np.load(BASE/'rig_input.npz')['A']
    lengths=np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]],axis=-1)
    def fall_measure(z):
        p=z['world_pose'];fk=z['world_fk'];ratios=np.linalg.norm(p[:,1:]-p[:,rig.parents[1:]],axis=-1)/lengths
        return dict(raw_position_to_rotation_fk_disagreement=float(np.linalg.norm(p-fk,axis=-1).mean()),
            segment_length_ratio_medians={rig.bone_names[j]:float(np.median(ratios[:,j-1])) for j in range(1,rig.n_bones)},
            raw_position_acceleration=float(np.linalg.norm(np.diff(p,n=2,axis=0)*12.8**2,axis=-1).mean()),
            fk_length_max_error=float(abs(np.linalg.norm(fk[:,1:]-fk[:,rig.parents[1:]],axis=-1)-lengths).max()))
    fall=dict(before=fall_measure(old),after=fall_measure(new),raw_position_change_mean=float(np.linalg.norm(old['world_pose']-new['world_pose'],axis=-1).mean()),
              limitation='AI video has no known 3D motion. Disagreement, lengths and smoothness are diagnostic, not source accuracy.')
    dump('fall_comparison.json',fall)
    beforebatch=np.load(BASE/'batch.npz');afterbatch=np.load(OUT/'candidate/fall_batch.npz')
    changed=[k for k in beforebatch.files if not np.array_equal(beforebatch[k],afterbatch[k])]
    allowed=['position','ref_position','memory_pose','memory_rot6d','rot6d_a','ref_rot6d_a','ref_image_embed']
    assert set(changed)==set(allowed),changed
    for k in afterbatch.files:assert np.isfinite(afterbatch[k]).all(),k
    assert np.array_equal(a['truth'],b['truth'])
    protocol=json.loads((OUT/'protocol.json').read_text());assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
    features=np.load(OUT/'control_features.npz')['features'];f0=np.load(BASE/'image_features.npz')['reference'].ravel();f1=features[0,0].ravel()
    assert np.dot(f0,f1)/np.linalg.norm(f0)/np.linalg.norm(f1)>.99
    audit=json.loads((OUT/'render_audit.json').read_text());assert max(x['blender_joint_max_error'] for x in audit['checks'])<1e-5
    assert all(x['alpha_boundary_nonzero']==0 for x in json.loads((OUT/'framing_audit.json').read_text()))
    previews={}
    for view in ['source','orthogonal']:
        for suffix in ['','_slow']:
            p=OUT/'candidate'/f'fall_{view}{suffix}.mp4'
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=duration,r_frame_rate,nb_read_frames','-of','json',str(p)]))['streams'][0]
            if not suffix:assert info['nb_read_frames']=='64' and float(info['duration'])==5.
            previews[p.name]=info
    validation=dict(technical_status='passed',frozen_input_hashes_unchanged=True,changed_fall_batch_fields=changed,
        exact_control_pose_coordinates_unchanged=True,render_joint_max_error=max(x['blender_joint_max_error'] for x in audit['checks']),
        no_control_image_boundary_clipping=True,neutral_re_render_feature_cosine=float(np.dot(f0,f1)/np.linalg.norm(f0)/np.linalg.norm(f1)),
        previews=previews,limitation='Technical validation does not approve animation, skin, contact or engine playback.')
    dump('validation.json',validation)
    print(json.dumps({k:metrics[k] for k in ['position_relative_improvement','fk_relative_improvement','position_regressing_cases','fk_regressing_cases']},indent=2))
    print('Means:',{k:v['mean'] for k,v in metrics.items() if isinstance(v,dict) and 'mean' in v})
    print('Fall:',json.dumps(fall,indent=2))


if __name__=='__main__':main()
