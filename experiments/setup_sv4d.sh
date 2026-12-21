#!/usr/bin/env bash
# Isolated research inference environment; leaves existing Animagic environments alone.
set -euo pipefail
export PATH="/root/.local/bin:$PATH"
export UV_CACHE_DIR=/tmp/sv4d-uv-cache UV_LINK_MODE=copy
TASK_ROOT=/workspace/animagic/sv4d
TASK_ENV=/tmp/animagic-sv4d-venv
SV4D_REF=e8cd657656fa5d61688191730d0e03242bf4ed44
mkdir -p "$TASK_ROOT" /workspace/weights/sv4d
if [ ! -d "$TASK_ROOT/generative-models/.git" ]; then
  git clone --depth 1 https://github.com/Stability-AI/generative-models.git "$TASK_ROOT/generative-models"
fi
git -C "$TASK_ROOT/generative-models" fetch --depth 1 origin "$SV4D_REF"
git -C "$TASK_ROOT/generative-models" checkout --detach "$SV4D_REF"
git -C "$TASK_ROOT/generative-models" rev-parse HEAD > "$TASK_ROOT/upstream_commit.txt"
if [ ! -x "$TASK_ENV/bin/python" ]; then
  uv venv --system-site-packages --python /usr/bin/python3 "$TASK_ENV"
fi
uv pip install --python "$TASK_ENV/bin/python" \
  'torch==2.8.0' 'torchvision==0.23.0' 'torchaudio==2.8.0' \
  'numpy<2' 'pytorch-lightning==2.0.1' 'torchmetrics==0.11.4' \
  'open-clip-torch==2.24.0' 'transformers==4.44.2' 'kornia==0.6.9' \
  omegaconf einops fire scipy pillow 'imageio[ffmpeg]' 'opencv-python-headless<4.12' \
  rembg onnxruntime safetensors 'huggingface-hub<1' invisible-watermark \
  webdataset natsort packaging 'setuptools<80' 'clip @ git+https://github.com/openai/CLIP.git'
uv pip install --python "$TASK_ENV/bin/python" --no-deps 'xformers==0.0.32.post2'
"$TASK_ENV/bin/python" -u - <<'PY'
from huggingface_hub import hf_hub_download
print('Downloading public SV4D 2.0 weights', flush=True)
hf_hub_download('stabilityai/sv4d2.0', 'sv4d2.safetensors', local_dir='/workspace/weights/sv4d')
print('Weights ready', flush=True)
PY
cd "$TASK_ROOT/generative-models"
"$TASK_ENV/bin/python" -u -c 'import torch; from scripts.sampling.simple_video_sample_4d2 import sample; print("SV4D imports ready", torch.__version__, flush=True)'
touch "$TASK_ROOT/setup_complete"
