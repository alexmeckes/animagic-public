"""Verify provenance and media independently of the visual quality decision."""
from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np

R=Path(__file__).resolve().parents[1]
P=R/'experiments/out/dog_turn_hop_stage1_overlap'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol=json.loads((P/'protocol.json').read_text())
    manifest=json.loads((P/'manifest.json').read_text())
    for name,h in protocol['frozen_inputs'].items():
        assert sha(R/name)==h, ('changed original',name)
    for name,h in protocol['input_hashes'].items():
        assert sha(P/name)==h, ('changed trial input',name)
    for name,h in manifest.items():
        assert sha(P/name)==h, ('download mismatch',name)
    assert sha(P/'worker.py')==protocol['worker_sha256']
    rr=json.loads((P/'run-record.json').read_text())
    assert rr['status']=='completed_needs_visual_review'
    assert rr['original_latents_unchanged'] and rr['stage0_generations']==0
    assert [r['frames'] for r in rr['stage1_windows']]==protocol['stage1_windows']
    assert [r['conditioned_frames'] for r in rr['stage1_windows']]==[[0],list(range(8,16)),list(range(15,24))]
    assert [r['name'] for r in rr['stage2_decodes']]==['baseline_replay','candidate']
    for name in ['stage1-control.json','opening-control.json','stage2-control.json']:
        assert json.loads((P/name).read_text())['passed'],name
    assert json.loads((P/'gpu-stop.json').read_text())['status']=='EXITED'
    v=np.load(P/'candidate/deformations_vertices.npy')
    f=np.load(P/'candidate/deformations_faces.npy')
    assert v.shape==(31,19829,3) and np.isfinite(v).all()
    assert np.array_equal(f,np.load(P/'baseline/deformations_faces.npy'))
    assert np.array_equal(v[:16],np.load(P/'baseline/deformations_vertices.npy')[:16])
    assert rr['candidate_latent_hashes'][:16]==protocol['latent_item_hashes'][:16]
    for i in range(31):
        a=np.load(P/f'independent/{i:04d}.npz')
        assert np.isfinite(a['vertices']).all() and a['faces'].max()<len(a['vertices'])
        if i<16:
            b=np.load(P/f'baseline-independent/{i:04d}.npz')
            assert np.array_equal(a['vertices'],b['vertices']) and np.array_equal(a['faces'],b['faces'])
    render=json.loads((P/'render-audit.json').read_text())
    assert all(max(bounds)<1 for view in render['candidate_screen_bound_fractions'].values() for bounds in view.values())
    movies=sorted(P.glob('comparison-*.mp4'))
    assert len(movies)==6
    for path in movies:
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate','-of','json',str(path)]))['streams'][0]
        assert int(info['nb_frames'])==31 and info['r_frame_rate']=='6/1'
        subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','null','-'],check=True)
    result=dict(status='passed',frozen_files=len(protocol['frozen_inputs']),remote_manifest_files=len(manifest),
        fully_decoded_movies=len(movies),controls_passed=True,original_inputs_unchanged=True,gpu_stopped=True,
        early_16_latents_spatial_and_tracked_meshes_exact=True,
        limits='Technical/provenance checks only, not visual or game-delivery acceptance.')
    (P/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
