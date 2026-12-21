#!/usr/bin/env bash
set -euo pipefail
# Build/unpack on the pod's local disk. The installed venv and model weights
# remain persistent; thousands of temporary files were very slow on RunPod MFS.
export UV_CACHE_DIR=/tmp/animagic-sam-body4d-uv-cache
export UV_LINK_MODE=copy
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libegl1 libgl1 libgl1-mesa-dri libosmesa6
TASK_ROOT=/workspace/animagic_sam_body4d
mkdir -p "$TASK_ROOT"
cd "$TASK_ROOT"
if [ ! -d source/.git ]; then
  git clone https://github.com/gaomingqi/sam-body4d.git source
fi
git -C source checkout --detach 21af1020979ef32ddf6be3597ef59a68bad2f1bf
if [ ! -x venv/bin/python ]; then uv venv --python python3 venv; fi
uv pip install --python venv/bin/python 'torch==2.7.1' 'torchvision==0.22.1' 'torchaudio==2.7.1' --index-url https://download.pytorch.org/whl/cu118
uv pip install --python venv/bin/python 'numpy==1.26.4' 'setuptools<81' wheel ninja 'huggingface_hub==0.36.2'
cat > constraints.txt <<'EOF'
numpy==1.26.4
torch==2.7.1
torchvision==0.22.1
torchaudio==2.7.1
huggingface_hub==0.36.2
setuptools<81
EOF
# Upstream declares mutually incompatible NumPy/OpenCV pins. Change metadata only.
venv/bin/python - <<'PY'
from pathlib import Path
p=Path('source/models/sam3/pyproject.toml');s=p.read_text();s=s.replace('"numpy==1.26"','"numpy>=1.26,<2"');p.write_text(s)
p=Path('source/pyproject.toml');s=p.read_text();s=s.replace('"opencv-python~=4.12.0.88"','"opencv-python~=4.11.0.86"');s=s.replace('MoGe.git"','MoGe.git@925b8ed835a7a9cdb7578ba15c658a0afc969030"');p.write_text(s)
p=Path('source/models/diffusion_vas/demo.py');s=p.read_text();s=s.replace('model_path_mask, dtype=torch.float16','model_path_mask, torch_dtype=torch.float16').replace('model_path_rgb, dtype=torch.float16','model_path_rgb, torch_dtype=torch.float16');p.write_text(s)
PY
uv pip install --python venv/bin/python -c constraints.txt -e source/models/sam3
uv pip install --python venv/bin/python -c constraints.txt -e source
# The diagnostic worker supplies a verified frame-zero selection box and then
# SAM3 masks. ViTDet/Detectron2 is unused by this explicit-mask path.
uv pip install --python venv/bin/python -c constraints.txt hydra-core hydra-submitit-launcher scikit-image loguru dill trimesh timm tensorboard psutil pytz
venv/bin/python -m pip --version >/dev/null 2>&1 || uv pip install --python venv/bin/python pip
venv/bin/python -m pip freeze > requirements-executed.txt
git -C source diff > dependency-metadata.patch
touch dependencies-installed
echo 'SAM-Body4D dependencies installed'
