"""Explicit novel-motion pipeline: preparation -> features -> joints -> rotations.

SkinTokens remains the independent prepare stage. This route uses its saved rig
through the same qualification and exported-motion review gates as other routes.
"""
from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path

import numpy as np

from . import mocap
from .media import probe
from .rig import load_rig
from .stages.export import export_skeletal
from .workspace import Workspace, slugify

STAGES = ('video', 'inputs', 'features', 'predict', 'decode', 'recover', 'opening', 'recover_review', 'skeletal', 'quality')


def validate_runtime(config):
    if not config.python.is_file():
        raise FileNotFoundError(f'MoCapAnything Python not found: {config.python}')
    required = [config.upstream/'examples/custom_rig/inference.yaml',
                config.upstream/'models/v2/video2pose2rot/model.py',
                config.models/'weights/video2pos2rot_epoch60.pt',
                config.models/'dino/model.safetensors', config.models/'t5/model.safetensors']
    if config.foreground == 'rmbg':
        required += [config.models/'bria/model.safetensors']
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f'Missing local model/runtime asset: {p}; no automatic downloads')
    code = ("import sys,json,importlib.metadata as m; "
            "print(json.dumps({'python':sys.version,'packages':{n:m.version(n) for n in "
            "['torch','torchvision','transformers','numpy','scipy','Pillow','opencv-python','PyYAML','safetensors']}}))")
    return json.loads(subprocess.check_output([str(config.python), '-c', code], text=True, timeout=30))


def run_mocap_concept(settings, name, concept, *, beats=None, seed=0, force=False,
                     from_stage=None, provider=None, view=None, playback=None, source_video=None):
    from .pipeline import (character_assets, check_character_rig, choose_view, _check_concept_export,
                           _apply_rig_status, _apply_workflow_summary, _playback_passed)
    from .stages.chain import generate_beats
    from .stages.video import get_provider

    if playback not in (None, 'loop', 'one-shot'):
        raise ValueError('playback must be loop or one-shot')
    if beats and len(beats) != 1:
        raise ValueError('The mocapanything route currently supports one continuous clip')
    if from_stage is not None and from_stage not in STAGES:
        raise ValueError(f'MoCapAnything stages: {", ".join(STAGES)}')
    config = mocap.read_config(settings.mocap_config)
    assets = character_assets(settings, name)
    rig_quality = check_character_rig(settings, name)
    if rig_quality['status'] != 'passed' and not settings.allow_unqualified_rig:
        raise RuntimeError(f"Rig qualification needs review: {rig_quality['report']}. "
                           'Use --allow-unqualified-rig only for a diagnostic run.')
    environment = validate_runtime(config)
    rig = load_rig(assets['rig_data'])
    cam_view = config.video_view or choose_view(concept, view or settings.video_view, settings.locomotion_view)
    if view and view != 'auto' and config.video_view and view != config.video_view:
        raise ValueError('--view conflicts with mocap-config video_view')
    camera_path = config.cameras or Path(assets['cameras_json'])
    cameras = json.loads(camera_path.read_text())
    reference = config.reference_image or assets['images'][config.reference_view]
    geometry = mocap.rig_contract(rig, cameras['cameras'][cam_view], cameras['cameras'][config.reference_view])
    # All input files and the complete decoder profile are checked before generation.
    source_video = Path(source_video).resolve() if source_video else None
    mocap.hashes([reference, camera_path, source_video, config.conditioning_video, config.masks, config.hinges])
    if config.hinges:
        profile = json.loads(config.hinges.read_text())
        index = {n: j for j, n in enumerate(rig.bone_names)}
        hinges = [mocap.Hinge(*(index[h[k]] for k in ('upper', 'joint', 'end')), tuple(h['axis']),
                             tuple(h['limits_deg'])) for h in profile['hinges']]
        mocap.decode_joints(rig.heads, rig.parents, rig.heads[None], hinges)
    ws = Workspace(settings)
    slug = slugify(concept)+f'--{cam_view}--mocapanything'+(f'--{playback}' if playback else '')
    cdir = ws.concept_dir(name, slug).resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    man = ws.concept_manifest(name, slug)
    summary_path = cdir/'summary.json'
    previous = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    previous.update(status='needs_review', export={}, quality={'status': 'checking'})
    mocap.write_json(summary_path, previous)
    rig_stage = ws.char_manifest(name).get('rig')
    man.meta(character=name, concept=concept, slug=slug, motion='mocapanything', view=cam_view,
             seed=seed, playback=playback, workflow='novel-motion video reconstruction',
             rig_stage=rig_stage, rig_reused=True,
             rig_qualification={'status': rig_quality['status'], 'report': rig_quality['report'],
                                'diagnostic_override': settings.allow_unqualified_rig},
             settings={'mocap': config.model_dump(mode='json'),
                       'character_profile': str(settings.character_profile) if settings.character_profile else None})
    stage_reused = {}
    def stage(name, contract, fn):
        refresh = force or (from_stage is not None and STAGES.index(name) >= STAGES.index(from_stage))
        previous_stage = man.get(name)
        result = mocap.cached_stage(man, cdir/'stages', name, contract, fn, refresh=refresh)
        stage_reused[name] = bool(previous_stage and previous_stage.get('directory') == result.get('directory'))
        return result
    def source(folder):
        if source_video:
            info = probe(settings, source_video)
            result = {'full': str(source_video), 'clips': [{'index': 0, 'path': str(source_video),
                       'beat': concept, 'provider': 'supplied', **info}], 'total_duration': info['duration']}
            mocap.write_json(folder/'source.json', result)
            return result
        if config.conditioning_video:
            raise ValueError('conditioning_video must be paired with --source-video; cannot condition an unrelated new generation')
        return generate_beats(settings, provider or get_provider(settings), beats or [concept],
            list(assets['images'].values()), assets['images'][cam_view], folder,
            view=cam_view.replace('_', '-'), seed=seed, playback=playback)
    video_contract = dict(source=mocap.hashes([source_video]) if source_video else None,
        rig=mocap.hashes([assets['rigged'], assets['images'][cam_view] if not source_video else None]), concept=concept, seed=seed,
        view=cam_view, playback=playback,
        generation=None if source_video else dict(provider=settings.video_provider, seconds=settings.clip_seconds,
            aspect=settings.aspect, resolution=settings.video_resolution, start_mode=settings.start_mode))
    video = stage('video', video_contract, source)
    source_path = Path(video['full'])
    conditioning = config.conditioning_video or source_path
    original_info, conditioning_info = probe(settings, source_path), probe(settings, conditioning)
    recovery_profile = None
    if config.contact_recovery:
        from .contact_recovery import read_profile
        import importlib.util
        for dependency in ('torch', 'cv2', 'PIL'):
            if importlib.util.find_spec(dependency) is None:
                raise ValueError(f'Contact recovery requires local {dependency}; install the recovery extra before inference')
        recovery_profile = read_profile(config.contact_recovery, rig, assets['rig_data'], source_path)
        if abs(recovery_profile.frames/recovery_profile.fps-original_info['duration']) > 1/recovery_profile.fps:
            raise ValueError('Contact recovery profile does not cover the source duration')
        source_camera = json.loads(recovery_profile.camera.path.read_text())['cameras'][recovery_profile.camera_view]
        if source_camera['resolution'] != [original_info['width'], original_info['height']]:
            raise ValueError('Recovery camera resolution must match native source observations')
    opening_profile = None
    if config.opening_pose:
        from .opening_pose import read_profile as read_opening
        opening_profile = read_opening(config.opening_pose, rig, assets['rig_data'], source_path)
        if opening_profile.frames != recovery_profile.frames or opening_profile.fps != recovery_profile.fps:
            raise ValueError('Opening and recovery timing differ')
    if abs(original_info['duration']-conditioning_info['duration']) > max(1/original_info['fps'], 1/conditioning_info['fps']):
        raise ValueError('Source and conditioning video durations differ; supply a synchronized full-clip derivative')
    worker_source = Path(__file__).parent/'remote/mocapanything_worker.py'
    runtime_files = [p for p in config.upstream.rglob('*') if p.suffix in ('.py', '.yaml') and '.git' not in p.parts]
    runtime = dict(upstream=mocap.hashes(runtime_files), worker=mocap.hashes([worker_source]),
                   python=str(config.python), device=config.device, environment=environment)
    def prepare(folder):
        np.savez_compressed(folder/'rig_base.npz', **geometry)
        # Camera/reference pairing and geometry are snapshotted together.
        mocap.write_json(folder/'cameras.json', cameras)
        return mocap.worker(config, 'inputs', folder, video=str(conditioning.resolve()),
                            reference=str(reference.resolve()), rig_input=str(folder/'rig_base.npz'))
    inputs = stage('inputs', dict(runtime=runtime, adapter=inspect.getsource(mocap.rig_contract),
        files=mocap.hashes([assets['rig_data'], assets['rigged'], camera_path, reference, source_path, conditioning, config.masks]),
        bria=mocap.hashes([config.models/'bria']) if config.foreground == 'rmbg' else None,
        frames=config.frames, foreground=config.foreground, video_view=cam_view,
        reference_view=config.reference_view), prepare)
    features = stage('features', dict(runtime=runtime, inputs=inputs['hashes'], seed=seed,
        models=mocap.hashes([config.models/'dino', config.models/'t5']), precision='float32'),
        lambda folder: mocap.worker(config, 'features', folder, rig_input=inputs['rig_input'],
            crops=inputs['crops'], reference=inputs['reference'], seed=seed))
    prediction = stage('predict', dict(runtime=runtime, inputs=inputs['hashes'], features=features['hashes'],
        adapter=inspect.getsource(mocap.batch_values), seed=seed,
        checkpoint=mocap.hashes([config.models/'weights/video2pos2rot_epoch60.pt']), precision='float32'),
        lambda folder: mocap.worker(config, 'predict', folder, rig_input=inputs['rig_input'],
            image_features=features['image_features'], joint_features=features['joint_features'], seed=seed))
    def decode(folder):
        result = mocap.decode_prediction(rig, inputs['rig_input'], prediction['raw_prediction'], folder,
                                         config.decoder, config.hinges)
        from .mocap_review import skeleton_preview
        result.update(skeleton_preview(settings, rig, Path(result['motion']), Path(inputs['rig_input']),
                                       Path(inputs['crops']), folder))
        return result
    decoded = stage('decode', dict(prediction=prediction['hashes'], rig_input=mocap.hashes([inputs['rig_input']]),
        code=mocap.hashes([Path(mocap.__file__), Path(__file__).with_name('pose_decode.py'),
                          Path(__file__).with_name('mocap_review.py')]),
        decoder=config.decoder, hinges=mocap.hashes([config.hinges])), decode)
    selected = decoded
    if recovery_profile is not None:
        from . import contact_recovery as recovery
        from .contact_recovery import recover_motion, skeleton_review
        def recover(folder):
            return recover_motion(rig, assets['rig_data'], decoded['motion'], config.contact_recovery,
                                  folder, source_path)
        solver_code = '\n'.join(inspect.getsource(getattr(recovery, n)) for n in
            ('PointObservation', 'Support', 'RecoveryProfile', 'read_profile', 'resample_prior',
             'correction_basis', 'Model', 'solve', 'recover_motion'))
        selected = stage('recover', dict(decode=decoded['hashes'],
            solver_code=solver_code,
            files=mocap.hashes([config.contact_recovery, recovery_profile.source.path, recovery_profile.camera.path,
                               assets['rig_data']]),
            dependencies=mocap.hashes([Path(__file__).with_name('camera.py'), Path(__file__).with_name('measurements.py'),
                                      Path(__file__).parent/'stages/fit.py'])), recover)
        recovered = selected
        if opening_profile is not None:
            from . import opening_pose
            selected = stage('opening', dict(motion=mocap.hashes([recovered['motion']]),
                files=mocap.hashes([config.opening_pose, opening_profile.reference.path, opening_profile.reference_image.path,
                    opening_profile.source.path, assets['rig_data'], Path(opening_pose.__file__), Path(__file__).parent/'stages/fit.py'])),
                lambda folder: opening_pose.recover(rig, assets['rig_data'], recovered['motion'], config.opening_pose, folder, source_path))
        review = stage('recover_review', dict(motion=mocap.hashes([selected['motion']]),
            code=inspect.getsource(skeleton_review), files=mocap.hashes([recovery_profile.source.path, recovery_profile.camera.path])),
            lambda folder: skeleton_review(settings, rig, selected['motion'], recovery_profile, folder))
        selected = dict(selected, skeleton_preview=review['skeleton_preview'], skeleton_slow=review['skeleton_slow'])
    def skeletal(folder):
        return export_skeletal(settings, assets['rigged'], Path(selected['bvh']), folder,
            preview=settings.preview, bake_npz=folder/'bake.npz', log_dir=folder/'logs',
            camera_json=camera_path, camera_view=cam_view, follow_root=False, loop=False)
    skel = stage('skeletal', dict(decode=selected['hashes'], rig=mocap.hashes([assets['rigged']]),
        camera=mocap.hashes([camera_path]), preview=settings.preview, preview_size=settings.preview_size,
        code=mocap.hashes([settings.blender_scripts/'apply_bvh.py', settings.blender_scripts/'_common.py',
                          Path(__file__).parent/'stages/export.py'])), skeletal)
    files = {'glb': skel['out'], 'bvh': selected['bvh'], 'source_video': str(source_path)}
    if skel.get('preview'):
        files['preview'] = skel['preview']
    man.done('export', dict(mode='skeletal', files=files, expected_bake=skel['bake_npz'],
                           frames=selected['frames'], fps=selected['fps'], first_frame=1))
    quality = _check_concept_export(settings, man, cdir, assets['rig_data'], playback)
    # Keep this dependency list for later check-motion invocations as well.
    evidence_paths = [str(camera_path), str(reference), str(source_path), str(conditioning), inputs['conditioning'],
        inputs['rig_input'], prediction['raw_prediction'], decoded['diagnostics'], decoded['motion'],
        decoded['skeleton_preview']]
    if recovery_profile is not None:
        evidence_paths += [str(config.contact_recovery), selected['evidence'], selected['motion'],
                           selected['diagnostics'], selected['skeleton_preview'], str(recovery_profile.camera.path)]
    if opening_profile is not None:
        evidence_paths += [str(config.opening_pose), str(opening_profile.reference.path), str(opening_profile.reference_image.path),
                           recovered['evidence'], recovered['motion'], recovered['diagnostics']]
        man.meta(opening_check=selected['diagnostics'])
    else:
        man.meta(opening_check=None)
    man.meta(mocap_evidence=[p for p in evidence_paths if Path(p).is_file()],
             stage_reused=stage_reused,
             actual_motion_service={'executor': 'local', 'device': prediction['device'],
                 'precision': prediction['precision'], 'inference_reused': stage_reused['predict'],
                 'contact_recovery_ran': bool(recovery_profile is not None and not stage_reused.get('recover')),
                 'opening_registration_ran': bool(opening_profile is not None and not stage_reused.get('opening')),
                 'rigging_ran_in_this_concept': False})
    summary = dict(character=name, concept=concept, slug=slug, dir=str(cdir), motion='mocapanything',
        view=cam_view, mode='skeletal', status=quality['status'], frames=selected['frames'], fps=selected['fps'],
        playback={'requested': playback, 'validated': _playback_passed(quality)},
        candidate_export=files, export=quality['approved_export'],
        quality={'status': quality['status'], 'report': quality['report']},
        motion_diagnostics=selected['diagnostics'], skeleton_preview=selected['skeleton_preview'],
        learned_baseline=decoded['learned_bvh'],
        mocap_uncertainties=json.loads(Path(decoded['diagnostics']).read_text())['limitations'])
    if recovery_profile is not None:
        summary['root_relative_diagnostics'] = decoded['diagnostics']
        summary['contact_recovery'] = {'profile': str(config.contact_recovery), 'evidence': recovered['evidence'],
                                       'status': 'experimental; subject to shared export gates'}
        summary['mocap_uncertainties'] = [x for x in summary['mocap_uncertainties'] if not x.startswith('No root travel')]
        summary['mocap_uncertainties'] += recovery_profile.assumptions
    if opening_profile is not None:
        summary['opening_pose'] = {'profile': str(config.opening_pose), 'report': selected['diagnostics']}
        summary['mocap_uncertainties'] += opening_profile.assumptions
    _apply_rig_status(summary, rig_quality)
    _apply_workflow_summary(summary, cdir, assets['rig_data'], camera_path, settings.character_profile)
    mocap.write_json(summary_path, summary)
    return summary
