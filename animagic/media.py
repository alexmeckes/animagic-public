"""ffmpeg / ffprobe helpers."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .config import Settings


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise MediaError(f"{' '.join(cmd[:3])} failed: {proc.stderr.strip()[-800:]}")
    return proc.stdout


def probe(settings: Settings, video: Path) -> dict:
    out = _run([settings.ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=r_frame_rate,nb_read_frames,width,height,duration",
                "-of", "json", str(video)])
    st = json.loads(out)["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    n = int(st.get("nb_read_frames") or 0)
    duration = float(st.get("duration") or (n / fps if fps else 0))
    return {"fps": fps, "n_frames": n, "duration": duration, "width": int(st["width"]), "height": int(st["height"])}


def extract_last_frame(settings: Settings, video: Path, out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    _run([settings.ffmpeg_bin, "-y", "-v", "error", "-sseof", "-0.08", "-i", str(video),
          "-update", "1", "-frames:v", "1", str(out_png)])
    if not out_png.exists():
        raise MediaError(f"failed to extract last frame of {video}")
    return out_png


def extract_frame(settings: Settings, video: Path, out_png: Path, time_s: float = 0.0) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    _run([settings.ffmpeg_bin, "-y", "-v", "error", "-ss", f"{time_s:.3f}", "-i", str(video),
          "-frames:v", "1", str(out_png)])
    return out_png


def still_to_video(settings: Settings, image: Path, out: Path, seconds: float, fps: int = 24) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    _run([settings.ffmpeg_bin, "-y", "-v", "error", "-loop", "1", "-i", str(image), "-t", f"{seconds}",
          "-r", str(fps), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p",
          "-c:v", "libx264", str(out)])
    return out


def resample_to_frames(settings: Settings, video: Path, out: Path, n_frames: int) -> dict:
    """Re-encode so the whole clip is exactly n_frames long (uniformly sampled)."""
    info = probe(settings, video)
    duration = info["duration"] or (info["n_frames"] / info["fps"])
    fps_eff = n_frames / duration
    out.parent.mkdir(parents=True, exist_ok=True)
    _run([settings.ffmpeg_bin, "-y", "-v", "error", "-i", str(video), "-vf", f"fps={fps_eff:.6f}",
          "-frames:v", str(n_frames), "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "16", str(out)])
    got = probe(settings, out)
    return {"path": out, "fps": fps_eff, "n_frames": got["n_frames"], "duration": duration}


def concat_videos(settings: Settings, videos: list[Path], out: Path, fps: int = 24) -> Path:
    """Concatenate chained clips. Clip k>0 was seeded with clip k-1's last frame, so its first frame is a duplicate
    and is dropped (keeps the video in step with the solved motion, which also drops it)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out.parent / "_concat"
    tmp_dir.mkdir(exist_ok=True)
    parts = []
    for i, v in enumerate(videos):
        if i == 0:
            parts.append(Path(v).resolve())
            continue
        t = tmp_dir / f"part_{i:02d}.mp4"
        _run([settings.ffmpeg_bin, "-y", "-v", "error", "-i", str(v), "-vf", "trim=start_frame=1,setpts=PTS-STARTPTS",
              "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "16", "-an", str(t)])
        parts.append(t.resolve())
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    _run([settings.ffmpeg_bin, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
          "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "16", "-an", str(out)])
    return out
