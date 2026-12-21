"""Pin inputs and verify official model access before provisioning a GPU."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import concurrent.futures

import httpx

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'experiments/out/sam_body4d'
REVISION='21af1020979ef32ddf6be3597ef59a68bad2f1bf'
FILES=[('facebook/sam3','sam3.pt'),('facebook/sam-3d-body-dinov3','model.ckpt'),('facebook/sam-3d-body-dinov3','assets/mhr_model.pt')]


def save(p,v):
    p.write_text(json.dumps(v,indent=2)+'\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    from animagic.config import Settings
    OUT.mkdir(exist_ok=True)
    source=OUT/'source'
    actual=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    assert actual==REVISION, 'Upstream source changed; review before reusing protocol'
    settings=Settings()
    token=settings.hf_token
    if not token:
        # Use the normal HF login cache when the optional client is available.
        try:
            from huggingface_hub import get_token
            token=get_token()
        except ImportError:
            cache=Path(os.getenv('HF_HOME',str(Path.home()/'.cache/huggingface')))/'token'
            if cache.is_file():token=cache.read_text().strip()
    def check(item):
        repo,file=item;url=f'https://huggingface.co/{repo}/resolve/main/{file}'
        try:
            r=httpx.head(url,headers={'Authorization':'Bearer '+token} if token else {},follow_redirects=True,timeout=25)
            return dict(repo=repo,file=file,status=r.status_code,accessible=r.is_success,error=r.headers.get('x-error-code'))
        except httpx.HTTPError as e:
            return dict(repo=repo,file=file,accessible=False,error=type(e).__name__)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        checks=list(pool.map(check,FILES))
    access=dict(token_configured=bool(token),files=checks,all_accessible=all(c['accessible'] for c in checks),inference_ran=False,gpu_provisioned=False)
    save(OUT/'checkpoint-access.json',access)
    sources={'control':ROOT/'experiments/out/salvage_run_control/reference/source_run.mp4','fall':ROOT/'experiments/out/salvage_goofy_fall/reference.mp4'}
    cases={}
    for case,p in sources.items():
        media=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,nb_frames,duration','-of','json',str(p)],text=True))['streams'][0]
        cases[case]=dict(source=str(p.relative_to(ROOT)),sha256=sha(p),media=media)
    protocol=dict(direction='SAM-Body4D independent video human reconstruction before target adaptation',upstream_revision=REVISION,cases=cases,
        hypothesis='SAM3 mask propagation plus enabled occlusion completion and shared MHR shape/scale improves video consistency over failed independent per-image poses.',
        planned_config=dict(completion_enabled=True,body_batch_size=32,smpl_export=False,gpu_class='80 GB CUDA, selected only after access succeeds'),
        budget='One human control, then one Salvage fall only after the control is usable. No paid GPU startup until all required checkpoint access is verified. No default promotion.',
        inputs='Native 24 FPS sources retained. No GVHMR 30 FPS resampling requirement applies. Known human control remains a supporting test, not a replacement for Salvage.',
        required_adapter_checks=['Preserve all frames including opening; automatic MP4 initializer starts detection at frame 10 in pinned upstream.', 'Native timing: upstream final JPG-to-MP4 helper defaults to 25 FPS; rebuild review media at source FPS.', 'Keep masks, completion outputs, missing-frame inventory, persistent IDs, MHR parameters, camera estimates and meshes before rendering/cleanup.', 'Compare source/orthogonal geometry, static opening, step, reach, landing and ending. Reconstruction in camera coordinates is not established world-up or grounded contacts.'],
        rigging='No SkinTokens, target rig or old pose predictions are inputs. Qualify canonical body before target transfer.',
        status='ready_for_gpu_setup' if access['all_accessible'] else 'blocked_on_official_checkpoint_access',inference_ran=False)
    save(OUT/'protocol.json',protocol)
    print(json.dumps(access,indent=2))
    print('Protocol saved. No GPU instance started.')


if __name__=='__main__':main()
