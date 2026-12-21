"""Frozen production-pipeline generalization test. Run from the recovered repo root."""
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path.cwd()))
from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.pipeline import character_assets, run_concept
from animagic.stages.ik import solve_ik_views
from animagic.stages.video import VideoRequest, build_prompt

NAME='raccoon_fresh'
CONCEPT=('The raccoon lowers into a clear crouch, then makes one short forward jump with all four paws '
         'visibly off the ground. It lands, absorbs the impact by bending its legs, takes two small '
         'recovery steps, and comes to a complete balanced stop on all four paws. '
         'The jump travels about one quarter of its body length. Keep the full body and all paws visible. '
         'No second jump. Finish the action by seven seconds and remain settled for the final second.')
OUT=Path('experiments/out/hard_jump')


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+'\n')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'concept.json').exists():
        print('Completed run already exists; not resubmitting',flush=True);return
    settings=Settings(backend='runpod',video_provider='omni',motion_source='track',clip_seconds=8,
        max_verts=5000,ik_iters=300,two_pass=True,cleanup='lock',reshoot=False,motion_prior='none',
        contact_weight=0.,runpod_auto_start=False,runpod_auto_stop=False)
    assets=character_assets(settings,NAME)
    protocol={
        'name':'Frozen hard-animation generalization test',
        'created_unix':time.time(),
        'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'character':NAME,'concept':CONCEPT,'playback':'one-shot','view':'side_high','seed':0,
        'generation_attempt_policy':'One generated clip, no quality-based regeneration; cached operational resumes only.',
        'settings':settings.model_dump(mode='json',exclude={'fal_key','minimax_api_key','runpod_api_key','hf_token'}),
        'solver_defaults':{k:str(v.default) for k,v in inspect.signature(solve_ik_views).parameters.items() if v.default is not inspect.Parameter.empty},
        'source_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('animagic').rglob('*.py'))},
        'rig_sha256':hashlib.sha256(assets['rigged'].read_bytes()).hexdigest(),
        'rig_data_sha256':hashlib.sha256(assets['rig_data'].read_bytes()).hexdigest(),
        'full_prompt':build_prompt(VideoRequest(CONCEPT,first_frame=assets['tracking_images']['side_high'],view='slightly elevated side',playback='one-shot'),'omni_tags'),
        'review_criteria':['source video completes crouch / airborne jump / landing / two recovery steps / settled ending',
            'reconstruction preserves event order and airborne body lift',
            'all four limbs plausible from source, opposite, and front cameras',
            'landing has weight absorption without severe leg/body collapse',
            'no invented repeated step or loop at ending',
            'export preserves the rig and animation at actual key times'],
        'ground_truth':'No 3D ground truth for this generated action; visual and internal checks only.',
        'optional_experiments':'SV4D, perfect tracks, periodic fitting, mirrored-leg completion, and penalty ablations are not used.'}
    if (OUT/'protocol.json').exists():
        old=json.loads((OUT/'protocol.json').read_text())
        for key in ['concept','settings','source_hashes','rig_sha256','rig_data_sha256','full_prompt','solver_defaults','view','playback','seed']:
            assert old[key]==protocol[key],f'Frozen protocol changed: {key}'
    else:
        dump(OUT/'protocol.json',protocol)
    backend=RunPodBackend(settings)
    started=time.monotonic()
    try:
        assert backend.find_pod() is not None,'Use the existing pod only'
        backend.up(wait_setup=False)
        result=run_concept(settings,NAME,CONCEPT,backend=backend,view='side_high',seed=0,playback='one-shot')
        dump(OUT/'concept.json',result)
        dump(OUT/'timing.json',{'seconds':time.monotonic()-started})
        print('Full pipeline completed',OUT/'concept.json',flush=True)
    except BaseException as exc:
        dump(OUT/'failure.json',{'type':type(exc).__name__,'message':str(exc),'seconds':time.monotonic()-started})
        raise
    finally:
        backend.stop()
        pod=backend.find_pod()
        dump(OUT/'pod_final_status.json',{'status':pod.get('desiredStatus') if pod else None})
        print('GPU final status',pod.get('desiredStatus') if pod else None,flush=True)


if __name__=='__main__':
    main()
