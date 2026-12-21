"""Modal app hosting animagic's GPU stages.

  rig   -> SkinTokens / TokenRig (VAST-AI):  mesh GLB -> rigged GLB (skeleton + skin weights)
  recon -> R-DMesh (Tencent Hunyuan):        video + mesh GLB -> GLB with one morph target per frame

Deploy once:      animagic modal-deploy             (= modal deploy animagic/remote/modal_app.py)
Fetch weights:    animagic modal-prepare-weights    (one-off, ~36 GB into the `animagic-weights` volume)
Smoke test:       modal run animagic/remote/modal_app.py::smoke --mesh path/to/mesh.glb

Both images are built from the upstream READMEs (see docs/research.md). They have NOT been
exercised end to end from this machine: expect to iterate on the first build.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

try:  # local side only: pick up HF_TOKEN from .env for the secret below
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # noqa: BLE001
    pass

APP_NAME = os.environ.get("ANIMAGIC_MODAL_APP_NAME", "animagic")
CUDA_IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"
FA_BASE = "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
FLASH_ATTN_TORCH27 = FA_BASE + "flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
FLASH_ATTN_TORCH28 = FA_BASE + "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
APT = ["git", "git-lfs", "wget", "ffmpeg", "build-essential", "ninja-build",
       "libgl1", "libglib2.0-0", "libxi6", "libxrender1", "libxkbcommon0", "libsm6", "libxext6", "libxxf86vm1", "libxfixes3"]
WEIGHTS_ROOT = "/weights"
RDMESH_WEIGHTS = f"{WEIGHTS_ROOT}/rdmesh"

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("animagic-weights", create_if_missing=True)
secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]

# --------------------------------------------------------------------------- images
skintokens_image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.11")
    .apt_install(*APT)
    .pip_install("torch==2.7.0", "torchvision==0.22.0", "torchaudio==2.7.0",
                 index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(
        "git clone --depth 1 https://github.com/VAST-AI-Research/SkinTokens.git /opt/SkinTokens",
        "cd /opt/SkinTokens && pip install -r requirements.txt",
        f"pip install {FLASH_ATTN_TORCH27}",
        "cd /opt/SkinTokens && python download.py --model",
    )
    .env({"XFORMERS_IGNORE_FLASH_VERSION_CHECK": "1", "PYTHONUNBUFFERED": "1"})
)

rdmesh_image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.11")
    .apt_install(*APT)
    .pip_install("torch==2.8.0", "torchvision==0.23.0")
    .run_commands("git clone --depth 1 https://github.com/Tencent-Hunyuan/R-DMesh /opt/R-DMesh")
    .pip_install("torchdiffeq", "tqdm", "einops", "bpy==4.4.0", "opencv-python-headless", "easydict", "diffusers",
                 "ftfy", "transformers==4.55.3", "eva-decord", "librosa", "imageio", "imageio-ffmpeg", "peft",
                 "huggingface_hub", "rembg", "onnxruntime", "pillow")
    .run_commands(f"pip install {FLASH_ATTN_TORCH28}")
    .env({"TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0", "FORCE_CUDA": "1", "MAX_JOBS": "8"})
    .run_commands("pip install --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@stable'",
                  gpu="A10G")
    .env({"PYTHONUNBUFFERED": "1", "U2NET_HOME": f"{WEIGHTS_ROOT}/rembg"})
)


def _tail(proc: subprocess.CompletedProcess, n: int = 80) -> str:
    return "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-n:])


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name) or "asset"


# --------------------------------------------------------------------------- rig
@app.function(image=skintokens_image, gpu="A10G", timeout=1800, secrets=secrets)
def rig(mesh_bytes: bytes, filename: str, use_skeleton: bool = False) -> dict:
    """SkinTokens TokenRig: GLB in, rigged GLB out. --use_transfer keeps the original textures/scale."""
    t0 = time.time()
    work = Path("/tmp/rig")
    shutil.rmtree(work, ignore_errors=True)
    (work / "in").mkdir(parents=True)
    (work / "out").mkdir(parents=True)
    ext = Path(filename).suffix.lower() or ".glb"
    src = work / "in" / f"{_safe(Path(filename).stem)}{ext}"
    src.write_bytes(mesh_bytes)
    dst = work / "out" / f"{src.stem}.glb"
    cmd = [sys.executable, "demo.py", "--input", str(src), "--output", str(dst), "--use_transfer"]
    if use_skeleton:
        cmd.append("--use_skeleton")
    proc = subprocess.run(cmd, cwd="/opt/SkinTokens", capture_output=True, text=True, timeout=1700)
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(f"SkinTokens failed (rc={proc.returncode}):\n{_tail(proc)}")
    return {"glb": dst.read_bytes(), "log": _tail(proc), "seconds": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------- recon
def _ensure_rdmesh_weights() -> None:
    marker = Path(RDMESH_WEIGHTS) / ".complete"
    if marker.exists():
        return
    from huggingface_hub import snapshot_download
    token = os.environ.get("HF_TOKEN") or None
    snapshot_download("JarrentWu/R-DMesh", local_dir=RDMESH_WEIGHTS, token=token)
    snapshot_download("Wan-AI/Wan2.2-TI2V-5B", local_dir=f"{RDMESH_WEIGHTS}/ckpts/Wan2.2-TI2V-5B", token=token)
    marker.touch()
    weights.commit()


def _link_ckpts(repo: Path) -> None:
    link = repo / "ckpts"
    target = Path(RDMESH_WEIGHTS) / "ckpts"
    if link.is_symlink() or link.exists():
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    link.symlink_to(target)


def _matte_video(src: Path, dst: Path) -> int:
    """Replace the background with pure black (R-DMesh expects a matted subject)."""
    import cv2
    import numpy as np
    from rembg import new_session, remove

    session = new_session("u2net")
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames_dir = dst.with_suffix("")
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True)
    n = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgba = remove(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), session=session)
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        comp = (rgba[..., :3].astype(np.float32) * alpha).astype(np.uint8)
        cv2.imwrite(str(frames_dir / f"{n:05d}.png"), cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
        n += 1
    cap.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", f"{fps:.4f}", "-i", str(frames_dir / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", str(dst)], check=True)
    shutil.rmtree(frames_dir, ignore_errors=True)
    return n


@app.function(image=rdmesh_image, gpu="A100-80GB", timeout=3600, volumes={WEIGHTS_ROOT: weights},
              secrets=secrets, scaledown_window=600)
def recon(video_bytes: bytes, mesh_bytes: bytes, name: str, opts: dict | None = None) -> dict:
    """R-DMesh: matted 64-frame video + static GLB -> GLB with per-frame morph targets."""
    opts = opts or {}
    t0 = time.time()
    _ensure_rdmesh_weights()
    repo = Path("/opt/R-DMesh")
    _link_ckpts(repo)
    safe = _safe(name)
    mesh_dir, vid_dir = repo / "test_data" / "meshes", repo / "test_data" / "videos"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)
    (mesh_dir / f"{safe}.glb").write_bytes(mesh_bytes)
    raw = Path("/tmp") / f"{safe}_raw.mp4"
    raw.write_bytes(video_bytes)
    target = vid_dir / f"{safe}.mp4"
    n_frames = _matte_video(raw, target) if opts.get("matte", True) else shutil.copy(raw, target) and None
    out_root = repo / "output_videos" / "rdmeshdit" / "f" / "rdmesh"
    for old in glob.glob(str(out_root / f"{safe}_*")):
        Path(old).unlink(missing_ok=True)
    cmd = [sys.executable, "test_drive.py", "--mesh_list", f"{safe}.glb", "--video_list", f"{safe}.mp4",
           "--rf_exp", "rdmeshdit", "--rf_epoch", "f", "--num_hops", "5", "--alpha_hops", "0.7",
           "--num_traj", str(opts.get("num_traj", 4096)), "--guidance_scale", str(opts.get("guidance_scale", 1.5)),
           "--export", "--just_export", "--seed", str(opts.get("seed", 666))]
    proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=3300)
    cands = sorted(out_root.glob(f"{safe}_*.glb")) if out_root.exists() else []
    if proc.returncode != 0 or not cands:
        raise RuntimeError(f"R-DMesh failed (rc={proc.returncode}, outputs={[c.name for c in cands]}):\n{_tail(proc)}")
    return {"glb": cands[0].read_bytes(), "log": _tail(proc), "seconds": round(time.time() - t0, 1),
            "matted_frames": n_frames, "output_name": cands[0].name}


@app.function(image=rdmesh_image, timeout=4 * 3600, volumes={WEIGHTS_ROOT: weights}, secrets=secrets)
def prepare_weights() -> list[str]:
    _ensure_rdmesh_weights()
    return sorted(str(p.relative_to(RDMESH_WEIGHTS)) for p in Path(RDMESH_WEIGHTS).rglob("*") if p.is_file())[:50]


@app.local_entrypoint()
def smoke(mesh: str, video: str | None = None) -> None:
    """modal run animagic/remote/modal_app.py::smoke --mesh assets/test_creature.glb [--video clip.mp4]"""
    out = rig.remote(Path(mesh).read_bytes(), Path(mesh).name, False)
    Path("smoke_rigged.glb").write_bytes(out["glb"])
    print(f"rig ok in {out['seconds']}s -> smoke_rigged.glb")
    if video:
        out = recon.remote(Path(video).read_bytes(), out["glb"], "smoke", {"seed": 1})
        Path("smoke_recon.glb").write_bytes(out["glb"])
        print(f"recon ok in {out['seconds']}s -> smoke_recon.glb ({out['output_name']})")
