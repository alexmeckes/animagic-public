#!/usr/bin/env bash
# Container system packages do not survive a stopped-pod resume; /workspace does.
set -euo pipefail
TASK_ROOT=/workspace/animagic_sam_body4d
TASK_PYTHON=/tmp/animagic-sam-body4d-runtime/venv/bin/python
if ! python3 -c 'import ctypes; ctypes.CDLL("libEGL.so.1"); ctypes.CDLL("libGL.so.1")' >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libgl1-mesa-dri libosmesa6 ffmpeg
fi
if [ ! -x "$TASK_PYTHON" ]; then
  bash "$TASK_ROOT/cache_sam_body4d_runtime.sh" stage
fi
echo 'System libraries and cached Python runtime ready; smoke check required next.'
