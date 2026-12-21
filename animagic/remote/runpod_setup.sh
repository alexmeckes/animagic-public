#!/usr/bin/env bash
# One-time environment build on a RunPod pod. Idempotent: every phase leaves a marker under /workspace/animagic
# and everything lives on /workspace so it survives pod stop/resume. Run via the agent as a background job.
set -euo pipefail
W=/workspace
A=$W/animagic
mkdir -p "$A" "$W/venvs" "$W/weights"
export DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
export UV_PYTHON_INSTALL_DIR=$W/uv-python UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/uv-cache} UV_LINK_MODE=copy
FA=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3
FA27=$FA/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
FA28=$FA/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
log() { echo "[setup $(date +%H:%M:%S)] $*"; }
# nproc reports the host's cores; the container's real CPU quota is in cgroup cpu.max (RunPod gives ~10 vCPUs per A100)
JOBS=$(nproc)
if read -r Q P < /sys/fs/cgroup/cpu.max 2>/dev/null && [ "$Q" != "max" ]; then JOBS=$(( (Q + P - 1) / P )); fi
[ "$JOBS" -ge 2 ] || JOBS=2
export OMP_NUM_THREADS=$JOBS MKL_NUM_THREADS=$JOBS

log "phase 0: system packages"
if [ ! -f "$A/.apt_done" ]; then
  apt-get update -qq
  apt-get install -y -qq git git-lfs wget curl ffmpeg build-essential ninja-build libgl1 libglib2.0-0 libxi6 \
    libxrender1 libxkbcommon0 libsm6 libxext6 libxxf86vm1 libxfixes3 >/dev/null
  touch "$A/.apt_done"
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
uv --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

log "phase 1: SkinTokens (rig)"
if [ ! -f "$A/.skintokens_done" ]; then
  [ -d "$W/SkinTokens" ] || git clone --depth 1 https://github.com/VAST-AI-Research/SkinTokens.git "$W/SkinTokens"
  PY=$W/venvs/skintokens/bin/python
  [ -x "$PY" ] || uv venv --python 3.11 "$W/venvs/skintokens"
  uv pip install --python "$PY" setuptools wheel ninja
  uv pip install --python "$PY" torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "$PY" -r "$W/SkinTokens/requirements.txt"
  uv pip install --python "$PY" "$FA27" hf_transfer
  (cd "$W/SkinTokens" && "$PY" download.py --model)
  touch "$A/.skintokens_done"
fi

log "phase 2: R-DMesh (recon) environment"
if [ ! -f "$A/.rdmesh_done" ]; then
  [ -d "$W/R-DMesh" ] || git clone --depth 1 https://github.com/Tencent-Hunyuan/R-DMesh "$W/R-DMesh"
  PY=$W/venvs/rdmesh/bin/python
  [ -x "$PY" ] || uv venv --python 3.11 "$W/venvs/rdmesh"
  uv pip install --python "$PY" setuptools wheel ninja
  uv pip install --python "$PY" torch==2.8.0 torchvision==0.23.0
  uv pip install --python "$PY" torchdiffeq tqdm einops bpy==4.4.0 opencv-python-headless easydict diffusers ftfy \
    transformers==4.55.3 eva-decord librosa imageio imageio-ffmpeg peft "huggingface_hub[cli]" rembg onnxruntime pillow
  uv pip install --python "$PY" "$FA28"
  log "compiling pytorch3d (10-30 min)"
  TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" FORCE_CUDA=1 MAX_JOBS="$JOBS" \
    uv pip install --python "$PY" --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"
  "$PY" -c "import torch, pytorch3d, flash_attn, bpy; print('rdmesh env ok', torch.__version__, torch.cuda.is_available())"
  touch "$A/.rdmesh_done"
fi

log "phase 3: R-DMesh weights (~36 GB; fallback tier only, set ANIMAGIC_RDMESH_WEIGHTS=1 to fetch)"
if [ "${ANIMAGIC_RDMESH_WEIGHTS:-0}" = "1" ] && [ ! -f "$W/weights/rdmesh/.complete" ]; then
  # RunPod images export HF_HUB_ENABLE_HF_TRANSFER=1; huggingface_hub then refuses to download without hf_transfer
  uv pip install --python "$W/venvs/rdmesh/bin/python" hf_transfer
  export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-1}
  HF=$W/venvs/rdmesh/bin/hf
  [ -x "$HF" ] || HF=$W/venvs/rdmesh/bin/huggingface-cli
  "$HF" download JarrentWu/R-DMesh --local-dir "$W/weights/rdmesh"
  "$HF" download Wan-AI/Wan2.2-TI2V-5B --local-dir "$W/weights/rdmesh/ckpts/Wan2.2-TI2V-5B"
  touch "$W/weights/rdmesh/.complete"
fi
rm -rf "$W/R-DMesh/ckpts"
ln -sfn "$W/weights/rdmesh/ckpts" "$W/R-DMesh/ckpts"
mkdir -p "$W/R-DMesh/test_data/meshes" "$W/R-DMesh/test_data/videos" "$W/weights/rembg"

log "phase 4: CoTracker3 (2D point tracking) in the R-DMesh venv"
if [ ! -f "$A/.cotracker_done" ]; then
  PY=$W/venvs/rdmesh/bin/python
  [ -d "$W/co-tracker" ] || git clone --depth 1 https://github.com/facebookresearch/co-tracker "$W/co-tracker"
  uv pip install --python "$PY" -e "$W/co-tracker" "imageio[ffmpeg]" opencv-python-headless
  mkdir -p "$W/weights/cotracker"
  [ -f "$W/weights/cotracker/scaled_offline.pth" ] || wget -q -O "$W/weights/cotracker/scaled_offline.pth" \
    https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth
  "$PY" -c "from cotracker.predictor import CoTrackerPredictor; print('cotracker import ok')"
  touch "$A/.cotracker_done"
fi

log "phase 5: ReCamMaster (video re-camera, second view for the skeleton solve)"
if [ ! -f "$A/.recammaster_done" ]; then
  [ -d "$W/ReCamMaster" ] || git clone --depth 1 https://github.com/KwaiVGI/ReCamMaster "$W/ReCamMaster"
  PY=$W/venvs/recam/bin/python
  [ -x "$PY" ] || uv venv --python 3.11 "$W/venvs/recam"
  uv pip install --python "$PY" "setuptools<80" wheel
  uv pip install --python "$PY" torch==2.8.0 torchvision==0.23.0
  # DiffSynth's setup.py imports pkg_resources: build against the venv's pinned setuptools, not an isolated env
  uv pip install --python "$PY" --no-build-isolation -e "$W/ReCamMaster"
  uv pip install --python "$PY" "huggingface_hub[cli]" hf_transfer imageio imageio-ffmpeg opencv-python-headless modelscope pandas
  mkdir -p "$W/weights/recam"
  HF=$W/venvs/recam/bin/hf; [ -x "$HF" ] || HF=$W/venvs/recam/bin/huggingface-cli
  export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-1}
  [ -f "$W/weights/recam/step20000.ckpt" ] || "$HF" download KwaiVGI/ReCamMaster-Wan2.1 step20000.ckpt --local-dir "$W/weights/recam"
  for f in models_t5_umt5-xxl-enc-bf16.pth Wan2.1_VAE.pth diffusion_pytorch_model.safetensors; do
    [ -f "$W/weights/recam/Wan2.1-T2V-1.3B/$f" ] || "$HF" download Wan-AI/Wan2.1-T2V-1.3B --local-dir "$W/weights/recam/Wan2.1-T2V-1.3B"
  done
  mkdir -p "$W/ReCamMaster/models/Wan-AI" "$W/ReCamMaster/models/ReCamMaster/checkpoints"
  ln -sfn "$W/weights/recam/Wan2.1-T2V-1.3B" "$W/ReCamMaster/models/Wan-AI/Wan2.1-T2V-1.3B"
  ln -sfn "$W/weights/recam/step20000.ckpt" "$W/ReCamMaster/models/ReCamMaster/checkpoints/step20000.ckpt"
  "$PY" -c "import diffsynth; print('diffsynth ok')"
  touch "$A/.recammaster_done"
fi

log "ALL DONE"
touch "$A/.setup_done"
