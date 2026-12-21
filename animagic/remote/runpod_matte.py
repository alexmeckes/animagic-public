"""Replace a video's background with pure black using rembg (R-DMesh expects a matted subject).

Runs inside the R-DMesh venv on the pod:  python runpod_matte.py in.mp4 out.mp4
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from rembg import new_session, remove

os.environ.setdefault("U2NET_HOME", "/workspace/weights/rembg")


def main(src: str, dst: str) -> None:
    session = new_session("u2net")
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames_dir = Path(dst).with_suffix("")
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
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", dst], check=True)
    shutil.rmtree(frames_dir, ignore_errors=True)
    print(f"matted {n} frames at {fps:.3f} fps -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
