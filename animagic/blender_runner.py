"""Run a script from animagic/blender inside headless Blender and parse its ANIMAGIC_RESULT line."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from .config import Settings


class BlenderError(RuntimeError):
    pass


def _to_args(kwargs: dict) -> list[str]:
    args: list[str] = []
    for k, v in kwargs.items():
        if v is None or v is False:
            continue
        flag = "--" + k.replace("_", "-")
        if v is True:
            args.append(flag)
        elif str(v).startswith("-"):
            args.append(f"{flag}={v}")
        else:
            args.extend([flag, str(v)])
    return args


def run_script(settings: Settings, script: str, log_path: Path | None = None, timeout: int = 3600, **kwargs) -> dict:
    script_path = settings.blender_scripts / f"{script}.py"
    if not script_path.exists():
        raise BlenderError(f"unknown blender script {script}")
    if not Path(settings.blender_bin).exists():
        raise BlenderError(f"Blender not found at {settings.blender_bin} (set ANIMAGIC_BLENDER_BIN)")
    cmd = [str(settings.blender_bin), "-b", "--factory-startup", "--python", str(script_path), "--", *_to_args(kwargs)]
    env = dict(os.environ)
    ffmpeg = shutil.which(settings.ffmpeg_bin)
    if ffmpeg:
        env["ANIMAGIC_FFMPEG"] = ffmpeg
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    out = proc.stdout + "\n--- stderr ---\n" + proc.stderr
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(" ".join(cmd) + "\n\n" + out)
    result = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("ANIMAGIC_RESULT:"):
            result = json.loads(line[len("ANIMAGIC_RESULT:"):])
            break
    if result is None or not result.get("ok"):
        tail = "\n".join(out.strip().splitlines()[-25:])
        msg = result.get("error") if result else f"no result line (rc={proc.returncode})"
        raise BlenderError(f"blender/{script} failed: {msg}\n{tail}")
    return result
