"""Freeze matched per-frame Stage-0 vs Stage-I shape evidence; no motion rerun."""
from pathlib import Path
import hashlib
import json
import py_compile
import shutil
import tarfile

R=Path(__file__).resolve().parents[1]
B=R/'experiments/out/dog_actionmesh_turn_hop'
S=R/'experiments/out/dog_turn_hop_latent_shapes'
O=R/'experiments/out/dog_turn_hop_stage1_overlap'
P=R/'experiments/out/dog_turn_hop_direct_shapes'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    P.mkdir(exist_ok=False)
    frames=[0,16,17,18,19]
    shutil.copytree(B/'checkpoint',P/'checkpoint')
    shutil.copy2(S/'independent/0000.npz',P/'checkpoint/opening-independent.npz')
    (P/'conditioned').mkdir()
    for i in frames:
        shutil.copy2(O/f'conditioned/{i:04d}.png',P/f'conditioned/{i:04d}.png')
    for name,source in [('source.mp4',B/'source.mp4'),('input',B/'input'),
        ('original-independent',S/'independent'),('overlap-independent',O/'independent')]:
        (P/name).symlink_to(source,target_is_directory=source.is_dir())
    worker=R/'experiments/run_turn_hop_direct_shapes_gpu.py'
    py_compile.compile(str(worker),doraise=True)
    shutil.copy2(worker,P/'worker.py')
    source_map={
        'actionmesh/external/triposg.py':S/'upstream/02-triposg.py',
        'actionmesh/preprocessing/mesh_processor.py':S/'upstream/03-mesh_processor.py',
        'third_party/TripoSG/triposg/pipelines/pipeline_triposg.py':S/'upstream/04-pipeline_triposg.py',
        'third_party/TripoSG/triposg/models/autoencoders/autoencoder_kl_triposg.py':S/'upstream/00-autoencoder_kl_triposg.py',
        'third_party/TripoSG/triposg/inference_utils.py':S/'upstream/01-inference_utils.py'}
    frozen=[B/'source.mp4',B/'raw-motion-review.json',B/'workflow-review.json',S/'workflow-review.json',
        O/'workflow-review.json',O/'protocol.json',O/'stage1-control.json',O/'stage2-control.json',
        B/'checkpoint/motion-latents.pt',B/'checkpoint/anchor-native.npz']
    for i in frames:
        frozen += [B/f'input/{i:04d}.png',O/f'conditioned/{i:04d}.png',
            S/f'independent/{i:04d}.npz',O/f'independent/{i:04d}.npz']
    pr=dict(path='Same beagle turning hop; upstream video-to-3D diagnosis, SkinTokens retained for final delivery.',
        hypothesis='If direct image-conditioned Stage0 yields a coherent source-like jump while StageI readouts are broken under the same spatial decoder, temporal shape prediction is a promising repair target. Failure of both routes leaves shared visibility/reconstruction limitations unresolved.',
        frames=frames,source_fps=6,frame_selection='Opening replay control0; takeoff16, failed turn/jump17, landing18 and compression19 selected before inference.',
        change='Direct Stage0 image-to-3D generation at each selected frame instead of motion-conditioned StageI prediction. Both use the same spatial VAE/extractor family.',
        fixed='Exact saved whole-sequence conditioned RGB images, cached TripoSG weights, float16, seed44,100 steps,guidance7.5,2048 tokens,flash depth9,bounds+-1.005. No new crop, alignment, scaling, temporal smoothing or mesh cleanup.',
        raw_policy='Call the unchanged inherited TripoSG pipeline with the wrapper-equivalent latent callback to retain raw extraction arrays; process opening only for exact control. No face/part filtering in comparisons.',
        opening_control='Require exact opening latent, raw extracted vertices/faces and seed44 postprocessed anchor vertices/faces. Stop on any mismatch.',
        comparison='Original StageI readout, stride8 StageI readout, direct Stage0 readout and source. Fixed opposite-side and quarter cameras; unchanged geometry. Separate connectedness from pose fidelity; coherent neutral anatomy does not pass a jumping pose.',
        representation='Five separate untextured meshes, no temporal correspondence, skeleton, skin or game animation. No StageI/II run or rig transfer.',
        budget='One GPU session,5 single-image calls,1800s worker limit; no seed/settings sweep.',
        limits=['Direct reconstructions have independent shape, scale and orientation priors; shared coordinates are not calibrated shared world poses.',
            'The routes also differ in denoiser and image conditioning, not only temporal history.',
            'A good direct mesh would show spatial-decoder capability for that pose, not prove hidden anatomy or identify a particular StageI bug.',
            'Bad direct and temporal outputs cannot by themselves separate visibility, generation, or spatial decoding errors.',
            'This diagnostic does not repair a full animation or qualify motion, skin, contacts, export or generalization.'],
        triposg_commit='fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c',
        upstream_hashes={name:sha(path) for name,path in source_map.items()},
        input_hashes={str(p.relative_to(P)):sha(p) for folder in ['checkpoint','conditioned'] for p in (P/folder).rglob('*') if p.is_file()},
        worker_sha256=sha(worker),frozen_inputs={str(p.relative_to(R)):sha(p) for p in frozen})
    (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
    (P/'workflow-review.json').write_text(json.dumps(dict(summary=dict(technical_status='not_run',status='needs_review',export=False),
        user_acceptance=None,baseline_rejection_preserved=True,representation=pr['representation']),indent=2)+'\n')
    with tarfile.open(P/'input.tar.gz','w:gz') as tar:
        for name in ['protocol.json','worker.py','checkpoint','conditioned']:
            tar.add(P/name,arcname=name)
    print('Prepared fixed frames',frames)


if __name__=='__main__':
    main()
