"""Validate the paired camera trial without converting integrity into approval."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
from PIL import Image

R=Path(__file__).resolve().parents[1]
P=R/'experiments/out/dog_camera_angle'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    pr=json.loads((P/'protocol.json').read_text())
    for name,digest in pr['frozen_inputs'].items():
        assert sha(R/name)==digest,name
    manifest=json.loads((P/'manifest.json').read_text())
    for name,digest in manifest.items():
        assert sha(P/name)==digest,name
    record=json.loads((P/'run-record.json').read_text())
    assert record['status']=='completed_needs_visual_review'
    assert record['anchor_generations']==record['stage1_calls']==record['stage2_calls']==2
    assert set(record['cases'])=={'side','quarter'}
    assert json.loads((P/'gpu-stop.json').read_text())['status']=='EXITED'
    truth=np.load(P/'truth.npz')
    reconstructed=np.einsum('fij,fvj->fvi',truth['rotations'],truth['unturned']-truth['pivot'])+truth['pivot']
    assert np.max(abs(reconstructed-truth['vertices']))<1e-12
    assert sha(P/'truth.npz')==pr['truth_sha256']
    m=json.loads((P/'measurements.json').read_text())
    assert m['evaluator_rigid_control']=='passed'
    assert json.loads((P/'evaluator-control.json').read_text())['status']=='passed'
    diagnostic=json.loads((P/'measurements-opening-axis-diagnostic.json').read_text())
    assert diagnostic['posthoc_opening_axis_diagnostic'] is True
    assert m.get('posthoc_opening_axis_diagnostic',False) is False
    assert m['cases']['quarter']['registration']['pose_comparison_valid'] is False
    assert all(row['centered_surface_p95_over_height'] is None and row['torso_rotation_error_degrees'] is None
               for row in m['cases']['quarter']['rows'])
    for name in ['side','quarter']:
        assert m['cases'][name]['first_write_assembly_exact']
        v=np.load(P/name/'output/deformations_vertices.npy');f=np.load(P/name/'output/deformations_faces.npy')
        assert v.shape[0]==31 and v.shape[2]==3 and np.isfinite(v).all()
        assert f.min()>=0 and f.max()<v.shape[1]
        assert len(list((P/name/'processed').glob('*.png')))==31
        reg=diagnostic['cases'][name]['registration']
        aligned=np.load(P/name/'aligned-recovery-opening-axis-diagnostic.npz')
        expected=v@(reg['scale']*np.asarray(reg['rotation'])).T+reg['translation']
        assert np.allclose(aligned['vertices'],expected,atol=1e-10,rtol=0)
        assert np.array_equal(aligned['faces'],f)
        for primary,secondary in zip(m['cases'][name]['rows'],diagnostic['cases'][name]['rows'],strict=True):
            for key in ['edge_log_strain_p95','fraction_edges_over2','fraction_triangles_below_tenth']:
                assert primary[key]==secondary[key],(name,key)
    for audit_name in ['render-audit.json','render-audit-opening-axis-diagnostic.json']:
        audit=json.loads((P/audit_name).read_text())
        assert all(max(bounds)<1 for methods in audit['screen_bound_fractions'].values() for bounds in methods.values())
    videos=[]
    for name in ['comparison-side','comparison-opposite','comparison-quarter','input-and-recovery']:
        data=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=r_frame_rate,nb_read_frames','-of','json',str(P/(name+'.mp4'))]))['streams'][0]
        assert data['r_frame_rate']=='6/1' and data['nb_read_frames']=='31'
        with Image.open(P/(name+'.gif')) as image:
            assert image.n_frames==31
        videos.append(name)
    result=dict(status='passed',frozen_sources=len(pr['frozen_inputs']),retrieved_artifacts=len(manifest),
        inputs=62,validated_videos=videos,meaning='Execution, geometry provenance, artifact integrity and media checks only. Visual quality is a separate decision.')
    (P/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
