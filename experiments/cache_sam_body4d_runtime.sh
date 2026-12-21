#!/usr/bin/env bash
# Cache the verified venv as one persistent archive, avoiding repeated small-file
# reads from RunPod MFS. Reuse only with the same Linux/Python 3.12 base runtime.
set -euo pipefail
TASK_ROOT=/workspace/animagic_sam_body4d
LOCAL_RUNTIME=/tmp/animagic-sam-body4d-runtime
ARCHIVE="$TASK_ROOT/runtime-venv.tar.gz"
case "${1:-stage}" in
  pack)
    test -x "$LOCAL_RUNTIME/venv/bin/python"
    tar -C "$LOCAL_RUNTIME" -I 'gzip -1' -cf "$ARCHIVE.tmp" venv
    mv "$ARCHIVE.tmp" "$ARCHIVE"
    sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
    ;;
  stage)
    if [ -e "$LOCAL_RUNTIME/venv" ]; then
      echo 'Runtime already exists; reuse it or move it aside only after its jobs stop.' >&2
      exit 1
    fi
    sha256sum -c "$ARCHIVE.sha256"
    mkdir -p "$LOCAL_RUNTIME"
    tar -C "$LOCAL_RUNTIME" -xzf "$ARCHIVE"
    touch "$LOCAL_RUNTIME/ready"
    ;;
  *) echo 'Usage: cache_sam_body4d_runtime.sh pack|stage' >&2; exit 2 ;;
esac
