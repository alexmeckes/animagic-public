"""One saved video and one diagnostic run recovery on Salvage's retained rig."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import fal_client
import httpx
import numpy as np
import torch

from animagic import vcache
from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.pipeline import run_concept
from animagic.rig import load_rig
from animagic.stages.motion_quality import evaluate_mesh
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import fk
from animagic.stages.rig_quality import limb_groups
from animagic.stages.playback import seam_report
from animagic.stages.video import VideoRequest, VideoResult, build_prompt

OUT = Path('experiments/out/salvage_run_pilot')
CHAR = Path('runs/salvage-pear')
POD = '9863e71m70hkst'
ENDPOINT = 'google/gemini-omni-flash/v1.1/image-to-video'
CONCEPT = ('The stocky biped deckhand runs in place with an energetic, slightly lumbering jogging gait. '
    'Alternate left and right strides with bent knees and a brief flight phase between each foot landing. '
    'Both arms swing opposite the legs with bent elbows, keeping the broad hands clear of the round belly. '
    'Keep the same body proportions and all tracking colors and surface markings unchanged. '
    'After a short transition from the initial pose, sustain at least four complete identical running cycles '
    'at a steady cadence, with no turn, no stopping, no hop in place and no direction change. '
    'Run on the spot without drifting horizontally; keep both boots and both arms readable throughout.')


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str)+'\n')


def settings():
    return Settings(backend='runpod', video_provider='omni', clip_seconds=8, max_verts=100000,
        motion_source='track', ik_iters=300, two_pass=True, cleanup='none',
        motion_prior='none', reshoot=False, contact_weight=0., preview=False,
        allow_unqualified_rig=True, runpod_auto_start=False, runpod_auto_stop=False)


def baseline():
    rig = load_rig(CHAR/'baseline/rig_data.npz')
    cache = vcache.load(CHAR/'baseline/walk_native.npz')
    # Source has 56 playback intervals plus a near-duplicate endpoint.
    cycle = cache['verts'][:-1]
    scale = 1.70/.854004
    world = cycle.copy()
    world[:, :, 1] -= np.arange(len(world))[:, None]/24 * (2./scale)
    report = evaluate_mesh(rig, {**cache, 'verts': world}, playback=None)
    report['status'] = 'diagnostic'
    report['context'] = {'controller_speed_mps': 2., 'model_scale': scale,
        'horizontal_motion': 'Apply controller travel along Blender -Y before contact inspection.',
        'loop': 'Reported separately on half-open in-place cycle; translating world trajectory is not periodic.',
        'rig_profile': {'legs': [['L_Thigh','L_Calf','L_Foot'], ['R_Thigh','R_Calf','R_Foot']],
                        'note': 'Explicit anatomical inspection profile only; generic production probe is unchanged.'}}
    report['half_open_loop'] = seam_report(cycle, rig.diag)
    seam = report['half_open_loop']
    seam['passed'] = bool(seam['seam_step_pct_diag'] <= max(.1,1.5*seam['interior_step_p95_pct_diag']) and
        seam['seam_acceleration_pct_diag_per_frame2'] <= max(.1,1.5*seam['interior_acceleration_p95_pct_diag_per_frame2']))
    dump(OUT/'baseline.json', report)
    prepared = load_rig(CHAR/'rig/rig_data.npz')
    axis = np.linalg.solve(prepared.arm_world[:3,:3], np.cross([0,-1,0],[0,0,1]))
    axis /= np.linalg.norm(axis)
    local = np.zeros((2,prepared.n_bones,3))
    for side in 'LR':
        for i, name in enumerate([side+'_Thigh',side+'_Calf',side+'_Foot']):
            bone = prepared.bone_names.index(name)
            local[0,bone] = axis*np.deg2rad(25)*(1 if i%2 == 0 else -1)
            local[1,bone] = -local[0,bone]
    R,t = fk(prepared,local,np.zeros((2,3)))
    vertices = motion_vertices(prepared,R,t)
    f = prepared.faces
    edges = np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
    results = []
    for group in limb_groups(prepared):
        e = edges[np.isin(edges,group['ids']).all(1)]
        length = np.linalg.norm(prepared.verts_world[e[:,0]]-prepared.verts_world[e[:,1]],axis=1)
        e,length = e[length>prepared.diag*1e-6],length[length>prepared.diag*1e-6]
        strain = np.abs(np.linalg.norm(vertices[:,e[:,0]]-vertices[:,e[:,1]],axis=-1)/length-1)*100
        results.append({'limb':prepared.bone_names[group['root']],
            'anatomical_crouch_extension_peak_pct':strain.max(1).tolist(),'p95':np.percentile(strain,95,axis=1).tolist()})
    dump(OUT/'anatomical_probes.json', {'scope':'Diagnostic primary-chain crouch/extension; no independently rotated twist bones; not full qualification', 'results':results})
    print('Saved movement-aware walk baseline', flush=True)


def generate(s):
    req = VideoRequest(CONCEPT, first_frame=CHAR/'rig/turnaround/side_high_tracking.png',
        duration_s=8, aspect='16:9', view='slightly elevated side', playback='loop')
    prompt = build_prompt(req, 'omni_tags')
    client = fal_client.SyncClient(key=s.fal_key)
    path = OUT/'request.json'
    if path.exists():
        data = json.loads(path.read_text())
        if data['prompt'] != prompt:
            raise ValueError('Saved request prompt changed')
        if not data.get('request_id'):
            raise RuntimeError('Submission outcome uncertain; recover request ID before retrying')
        handle = client.get_handle(ENDPOINT, data['request_id'])
    else:
        image_url = client.upload_file(str(req.first_frame))
        data = {'prompt': prompt, 'endpoint': ENDPOINT, 'status': 'submitting',
                'source_sha256': hashlib.sha256((CHAR/'source.glb').read_bytes()).hexdigest(),
                'reference_sha256': hashlib.sha256(req.first_frame.read_bytes()).hexdigest()}
        dump(path, data)
        handle = client.submit(ENDPOINT, arguments={'prompt': prompt, 'image_url': image_url,
                              'duration': 8, 'aspect_ratio': '16:9', 'resolution': '720p'})
        data.update(request_id=handle.request_id, status='submitted'); dump(path, data)
    print('Video request', data['request_id'], flush=True)
    result_path = OUT/'video_result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else handle.get()
    dump(result_path, result)
    video = OUT/'reference.mp4'
    if not video.exists():
        with httpx.stream('GET', result['video']['url'], follow_redirects=True, timeout=600) as r:
            r.raise_for_status()
            with video.with_suffix('.partial').open('wb') as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        video.with_suffix('.partial').replace(video)
    data.update(status='completed', video_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    dump(path, data)
    print('Saved', video, flush=True)


class SavedVideo:
    name = 'fal:omni:saved'

    def generate(self, req, out):
        data = json.loads((OUT/'request.json').read_text())
        if req.concept != CONCEPT:
            raise ValueError('Saved video does not match concept')
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OUT/'reference.mp4', out)
        return VideoResult(out, self.name, ENDPOINT,
            {'request_id': data['request_id'], 'prompt': data['prompt'], 'reused_saved_video': True}, 0.)


class ExistingPod(RunPodBackend):
    def create(self, *args, **kwargs):
        raise RuntimeError('This pilot may only reuse the existing pod')

    def recon(self, *args, **kwargs):
        raise RuntimeError('Reprojection router rejected the skeletal fit. Retain its diagnostic GLB; a vertex-cache fallback cannot serve this shared-rig suite.')


def recover(s):
    if not (OUT/'reference.mp4').exists():
        raise RuntimeError('Generate and inspect reference first')
    backend = ExistingPod(s)
    pod = backend.find_pod()
    if not pod or pod['id'] != POD:
        raise RuntimeError('Expected existing dedicated pod is unavailable')
    dump(OUT/'protocol.json', {'concept': CONCEPT, 'view': 'side_high', 'playback': 'loop',
        'settings': s.model_dump(mode='json', exclude={'fal_key','minimax_api_key','runpod_api_key','hf_token'}),
        'diagnostic_override_reason': 'User-requested run pilot on retained rig. Known walk and generic twist-bone probes fail; retain needs_review and do not promote to game.',
        'cleanup_reason': 'Stationary-world foot locking is incompatible with in-place locomotion; evaluate controller-space contacts separately.',
        'attempt_policy': 'One successful saved video after one terminal provider failure; no quality-based regeneration. Preserve source, skin and repair bones.'})
    torch.set_num_threads(2)
    started = time.monotonic()
    try:
        backend.up(wait_setup=False)
        result = run_concept(s, 'salvage-pear', CONCEPT, backend=backend, provider=SavedVideo(),
                             view='side_high', seed=0, playback='loop')
        dump(OUT/'result.json', result)
        print('Pilot completed', result.get('status'), flush=True)
    except BaseException as exc:
        dump(OUT/'failure.json', {'type': type(exc).__name__, 'message': str(exc)})
        raise
    finally:
        backend.stop()
        pod = backend.find_pod()
        dump(OUT/'pod_final.json', {'id': pod['id'] if pod else None,
             'status': pod.get('desiredStatus') if pod else None, 'elapsed_seconds': time.monotonic()-started})
        print('GPU final status', pod.get('desiredStatus') if pod else None, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['baseline','generate','recover'])
    stage = p.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == 'baseline': baseline()
    elif stage == 'generate': generate(settings())
    else: recover(settings())
