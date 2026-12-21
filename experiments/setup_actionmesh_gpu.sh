#!/usr/bin/env bash
set -euo pipefail
ROOT=/workspace/animagic_actionmesh
mkdir -p "$ROOT/source" "$ROOT/cases/raccoon" "$ROOT/source/third_party"
tar --no-same-owner --no-same-permissions -xzf "$ROOT/source.tar.gz" -C "$ROOT/source"
tar --no-same-owner --no-same-permissions -xzf "$ROOT/input.tar.gz" -C "$ROOT/cases/raccoon"
if [ ! -d "$ROOT/source/third_party/TripoSG/.git" ]; then
  git clone --filter=blob:none https://github.com/VAST-AI-Research/TripoSG.git "$ROOT/source/third_party/TripoSG"
fi
git -C "$ROOT/source/third_party/TripoSG" checkout fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c
if [ ! -x "$ROOT/venv/bin/python" ]; then python3 -m venv --system-site-packages "$ROOT/venv"; fi
export MAX_JOBS=4
"$ROOT/venv/bin/python" -m pip install setuptools wheel ninja
"$ROOT/venv/bin/python" -m pip install --no-build-isolation diso
"$ROOT/venv/bin/python" -m pip install -r "$ROOT/source/requirements.txt" timm
"$ROOT/venv/bin/python" -m pip install -e "$ROOT/source"
cd "$ROOT/source"
"$ROOT/venv/bin/python" -c 'import torch; from actionmesh.pipeline import ActionMeshPipeline; print("IMPORT_OK",torch.__version__,torch.cuda.get_device_name(0))'
"$ROOT/venv/bin/python" -m pip freeze > "$ROOT/cases/raccoon/packages.txt"
"$ROOT/venv/bin/python" "$ROOT/run_actionmesh_gpu.py"
tar -czf "$ROOT/raccoon-result.tar.gz" -C "$ROOT/cases/raccoon" output packages.txt run-record.json
