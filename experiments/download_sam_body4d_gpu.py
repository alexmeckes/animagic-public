"""Fetch upstream-required checkpoints with pinned Hub revisions and persisted evidence."""
from pathlib import Path
import importlib.util
import json
import os
import time
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT=Path('/workspace/animagic_sam_body4d')
CKPT=ROOT/'checkpoints'
CKPT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('setup_specs',ROOT/'source/scripts/setup.py')
module=importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name]=module
spec.loader.exec_module(module)
_,repos,files=module.build_specs()
api=HfApi(token=os.environ.get('HF_TOKEN'))
manifest=ROOT/'checkpoint-manifest.json'
state=json.loads(manifest.read_text()) if manifest.exists() else {}
for repo in sorted({r.repo_id for r in repos+files}|{'depth-anything/Depth-Anything-V2-Large'}):
    if repo not in state:
        info=api.model_info(repo,files_metadata=True)
        state[repo]=dict(revision=info.sha,files={f.rfilename:dict(bytes=f.size,sha256=f.lfs.sha256 if f.lfs else None) for f in info.siblings})
        manifest.write_text(json.dumps(state,indent=2)+'\n')
for item in files:
    destination=CKPT/item.rel_out
    cached=hf_hub_download(item.repo_id,item.filename,revision=state[item.repo_id]['revision'],local_dir=CKPT/item.repo_id.split('/')[-1])
    assert Path(cached)==destination,(cached,destination)
    print('Downloaded',item.name,flush=True)
repo='depth-anything/Depth-Anything-V2-Large'
hf_hub_download(repo,'depth_anything_v2_vitl.pth',revision=state[repo]['revision'],local_dir=CKPT)
for item in repos:
    snapshot_download(item.repo_id,revision=state[item.repo_id]['revision'],local_dir=CKPT/item.rel_out_dir,max_workers=4)
    print('Downloaded',item.name,flush=True)
from omegaconf import OmegaConf
cfg=OmegaConf.load(ROOT/'source/configs/body4d.yaml')
cfg.paths.ckpt_root=str(CKPT)
cfg.sam_3d_body.batch_size=32
cfg.completion.enable=True
cfg.runtime.output_dir=str(ROOT/'outputs')
cfg.runtime.smpl_export=False
OmegaConf.save(cfg,ROOT/'config.yaml')
(ROOT/'checkpoints-ready').write_text(str(time.time()))
print('Checkpoints and experiment config ready',flush=True)
