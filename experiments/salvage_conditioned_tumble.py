"""One held-out forward tumble on the saved conditioned SkinTokens deckhand.

Run stages separately: prepare, generate, recover. Inspect the saved reference
before recover and write source_review.json with its hash and decision.
No new neural rig prediction, compression fitting, or quality-based resampling.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal
import struct
import time

import fal_client
import httpx
import numpy as np
import torch

from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.pipeline import prepare_character, run_concept
from animagic.rig import load_rig
from animagic.stages.video import VideoRequest, VideoResult, build_prompt
from experiments.conditioned_binding_audit import corner_rows
from experiments.preserve_salvage_mesh import read

OUT = Path('experiments/out/salvage_conditioned_tumble')
NAME = 'salvage-conditioned-tumble'
CHAR = Path('runs') / NAME
CACHED = Path('experiments/out/salvage_skintokens_conditioned')
SOURCE = CACHED / 'conditioned_fit4/rigged.glb'
POD = '9863e71m70hkst'
ENDPOINT = 'google/gemini-omni-flash/v1.1/image-to-video'
CONCEPT = ('The stocky biped deckhand performs one controlled forward ground tumble and gets back to his feet. '
    'From the initial standing pose, lower both arms and crouch, plant both hands on the floor, tuck the chin '
    'and roll forward over the shoulders and rounded back with both knees tucked. The hips and boots pass '
    'over the torso during one complete forward somersault on the ground. Then place both boots on the floor '
    'and rise to a balanced standing pose with relaxed arms. Finish the roll and recovery by second seven '
    'and hold still for the final second. Travel forward by roughly one body length, keeping the whole '
    'character inside the frame. Keep the same broad belly, short legs, hands, boots, cap, facial features, '
    'and all colored tracking patches and surface markings. One ground roll only; no aerial flip or repeat.')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str)+'\n')


def settings():
    return Settings(backend='runpod', video_provider='omni', clip_seconds=8,
        max_verts=100000, character_profile=Path('profiles/salvage-humanoid-qualification.json'),
        action_prior=None, motion_source='track', ik_iters=300, two_pass=True,
        cleanup='none', motion_prior='none', reshoot=False, contact_weight=0.,
        preview=False, allow_unqualified_rig=True, runpod_auto_start=False, runpod_auto_stop=False)


def prepare(s):
    # Only rename joint labels. The entire binary payload remains byte-identical.
    target = OUT/'semantic_rig.glb'
    mapping = json.loads((CACHED/'semantic_map.json').read_text())
    doc, binary = read(SOURCE)
    names = [doc['nodes'][i]['name'] for i in doc['skins'][0]['joints']]
    assert set(names) == set(mapping) and len(names) == 22
    assert not doc.get('animations')
    for i in doc['skins'][0]['joints']:
        doc['nodes'][i]['name'] = mapping[doc['nodes'][i]['name']]
    js = json.dumps(doc, separators=(',', ':')).encode(); js += b' '*(-len(js)%4)
    blob = (struct.pack('<III', 0x46546c67, 2, 28+len(js)+len(binary)) +
        struct.pack('<II', len(js), 0x4e4f534a)+js+struct.pack('<II', len(binary), 0x004e4942)+binary)
    if target.exists():
        assert target.read_bytes() == blob, 'Frozen rig changed'
    else:
        target.write_bytes(blob)
    assert read(target)[1] == read(SOURCE)[1]
    prepare_character(s, NAME, target, keep_rig=True, front='-y')
    source = load_rig(CACHED/'conditioned_fit4/export_rig_data.npz')
    actual = load_rig(CHAR/'rig/rig_data.npz')
    rows, report = corner_rows(source.verts_world, source.faces, actual.verts_world, actual.faces, source.diag*1e-5)
    source_names = [mapping[n] for n in source.bone_names]
    columns = np.array([source_names.index(n) for n in actual.bone_names])
    werr = float(abs(actual.weights-source.weights[rows][:, columns]).max())
    herr = float(abs(actual.heads-source.heads[columns]).max())
    rerr = float(abs(actual.rest_rot-source.rest_rot[columns]).max())
    expected_parents = [-1 if source.parents[c] < 0 else actual.bone_names.index(source_names[source.parents[c]]) for c in columns]
    assert np.array_equal(expected_parents, actual.parents)
    assert werr < 1e-5 and herr < source.diag*1e-5 and rerr < 1e-4
    np.save(OUT/'prepared_to_cached_rows.npy', rows)
    dump(OUT/'rig_audit.json', {**report, 'source_sha256': sha(SOURCE), 'semantic_sha256':sha(target),
        'prepared_sha256':sha(CHAR/'rig/rigged.glb'), 'binary_unchanged_by_rename':True,
        'max_weight_error':werr, 'max_head_error':herr, 'max_rest_rotation_error':rerr,
        'hierarchy_preserved':True, 'bones':actual.bone_names, 'mapping':mapping})
    sources = [SOURCE, CACHED/'prediction_complete.json', CACHED/'semantic_map.json',
        CHAR/'rig/rigged.glb', CHAR/'rig/rig_data.npz', CHAR/'rig/turnaround/side_high_tracking.png',
        Path(__file__), Path('animagic/pipeline.py'), Path('animagic/stages/ik.py'),
        Path('animagic/recovery.py'), Path('animagic/stages/refine.py'), s.character_profile]
    protocol = {'character':NAME, 'concept':CONCEPT, 'path':'novel-motion video reconstruction',
        'rig':'Reuse saved 22-joint supplied-skeleton SkinTokens prediction and frozen pose-aware four-weight compression.',
        'new_rig_prediction':False, 'new_compression_fit':False,
        'view':'side_high', 'playback':'one-shot', 'motion':'world-space forward travel; return to standing',
        'settings':s.model_dump(mode='json', exclude={'fal_key','minimax_api_key','runpod_api_key','hf_token'}),
        'hashes':{str(p):sha(p) for p in sources},
        'hypothesis':'Saved conditioned rig plus existing video tracking/recovery can recover a held-out nonperiodic ground roll.',
        'diagnostic_override':'Binding remains unqualified: frozen run and independent poses have known deformation failures.',
        'priors':'No running exemplar, upright posture constraint, loop closure or stationary-foot cleanup. Anatomy profile only declares independent probes.',
        'unknowns':'Single-view hidden limbs/depth; hand, back and shoulder floor contacts have no dedicated optimizer.',
        'budget':'One saved 8-second source video; one tracking/recovery attempt; existing pod only; no automatic environment rebuild; 40 minute recovery timeout.',
        'fallback':'Keep skeletal diagnostic if router rejects. Dense vertex-cache fallback changes representation and is a separate experiment.'}
    dump(OUT/'protocol.json', protocol)
    print('Prepared and audited frozen conditioned rig', flush=True)


def generate(s):
    protocol = json.loads((OUT/'protocol.json').read_text())
    for p, digest in protocol['hashes'].items():
        assert sha(p) == digest, f'Frozen input changed: {p}'
    req = VideoRequest(CONCEPT, first_frame=CHAR/'rig/turnaround/side_high_tracking.png',
        duration_s=8, aspect='16:9', view='slightly elevated side', playback='one-shot')
    prompt = build_prompt(req, 'omni_tags')
    client = fal_client.SyncClient(key=s.fal_key)
    path = OUT/'request.json'
    if path.exists():
        data = json.loads(path.read_text())
        assert data['prompt'] == prompt and data['reference_sha256'] == sha(req.first_frame)
        if not data.get('request_id'):
            raise RuntimeError('Submission outcome uncertain; retrieve request ID before retrying')
        handle = client.get_handle(ENDPOINT, data['request_id'])
    else:
        image_url = client.upload_file(str(req.first_frame))
        data = {'prompt':prompt, 'endpoint':ENDPOINT, 'status':'submitting',
            'reference_sha256':sha(req.first_frame), 'seed_supported':False}
        dump(path,data)
        handle = client.submit(ENDPOINT, arguments={'prompt':prompt,'image_url':image_url,
            'duration':8,'aspect_ratio':'16:9','resolution':'720p'})
        data.update(request_id=handle.request_id,status='submitted'); dump(path,data)
    print('Video request',data['request_id'],flush=True)
    result_path = OUT/'video_result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else handle.get()
    dump(result_path,result)
    video = OUT/'reference.mp4'
    if not video.exists():
        with httpx.stream('GET',result['video']['url'],follow_redirects=True,timeout=600) as r:
            r.raise_for_status()
            with video.with_suffix('.partial').open('wb') as f:
                for chunk in r.iter_bytes(): f.write(chunk)
        video.with_suffix('.partial').replace(video)
    data.update(status='completed',video_sha256=sha(video));dump(path,data)
    print('Saved',video,flush=True)


class SavedVideo:
    name = 'fal:omni:saved'
    def generate(self, req, out):
        data = json.loads((OUT/'request.json').read_text())
        assert req.concept == CONCEPT and sha(OUT/'reference.mp4') == data['video_sha256']
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OUT/'reference.mp4',out)
        return VideoResult(out,self.name,ENDPOINT,{'request_id':data['request_id'],
            'prompt':data['prompt'],'reused_saved_video':True},0.)


class ExistingPod(RunPodBackend):
    def create(self,*args,**kwargs):
        raise RuntimeError('This trial may only reuse the existing pod')
    def ensure_setup(self,*args,**kwargs):
        # Older pod health responses can omit optional tracker markers. Check
        # the actual dependency before deciding setup/rebuild is required.
        if getattr(self, '_tracker_verified', False):
            return
        command = "/workspace/venvs/rdmesh/bin/python -c \"from pathlib import Path; from cotracker.predictor import CoTrackerPredictor; p=Path('/workspace/weights/cotracker/scaled_offline.pth'); assert p.is_file() and p.stat().st_size > 1000000; print('CoTracker import and checkpoint present')\""
        jid = self._client.job(command)
        dump(OUT/'tracker_readiness_job.json', {'id':jid, 'command':command})
        try:
            self._client.wait_job(jid, timeout=600, poll=5, label='tracker readiness')
        finally:
            dump(OUT/'tracker_readiness.json', self._client.job_status(jid,tail=20000))
        self._tracker_verified = True

    def recon(self,*args,**kwargs):
        raise RuntimeError('Skeletal fit rejected by routing. Preserve diagnostic skeleton; vertex-cache fallback is outside this shared-rig trial.')


def recover(s):
    review = json.loads((OUT/'source_review.json').read_text())
    assert review['video_sha256'] == sha(OUT/'reference.mp4') and review['proceed_to_diagnostic_recovery'] is True
    protocol = json.loads((OUT/'protocol.json').read_text())
    for p,digest in protocol['hashes'].items(): assert sha(p) == digest, f'Frozen input changed: {p}'
    backend = ExistingPod(s); pod = backend.find_pod()
    assert pod and pod['id'] == POD, 'Expected existing pod missing'
    torch.set_num_threads(2)
    started = time.monotonic()
    def timeout(*args): raise TimeoutError('Bounded 40-minute recovery budget reached')
    old = signal.signal(signal.SIGALRM,timeout);signal.alarm(2400)
    try:
        backend.up(wait_setup=False)
        dump(OUT/'gpu_health.json',backend.client(ensure_setup=False).health())
        result = run_concept(s,NAME,CONCEPT,backend=backend,provider=SavedVideo(),
            view='side_high',seed=20260911,playback='one-shot')
        dump(OUT/'result.json',result)
        print('Trial completed',result.get('status'),flush=True)
    except BaseException as exc:
        dump(OUT/'failure.json',{'type':type(exc).__name__,'message':str(exc)});raise
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,old)
        backend.stop();pod = backend.find_pod()
        dump(OUT/'pod_final.json',{'id':pod['id'] if pod else None,
            'status':pod.get('desiredStatus') if pod else None,'elapsed_seconds':time.monotonic()-started})
        print('Pod stopped',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__);parser.add_argument('stage',choices=['prepare','generate','recover'])
    args = parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    globals()[args.stage](settings())
