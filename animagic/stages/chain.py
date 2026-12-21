"""Generate one clip per beat, chaining first frames, then concatenate."""
from __future__ import annotations

from pathlib import Path

from ..config import Settings
from ..media import concat_videos, extract_last_frame, probe
from .video import VideoProvider, VideoRequest


def generate_beats(settings: Settings, provider: VideoProvider, beats: list[str], reference_images: list[Path],
                   start_frame: Path | None, out_dir: Path, *, view: str = "three-quarter",
                   seed: int | None = None, start_mode: str | None = None, playback: str | None = None) -> dict:
    if playback not in (None, 'loop', 'one-shot'):
        raise ValueError('playback must be loop or one-shot')
    if playback == 'loop' and len(beats) != 1:
        raise ValueError('A loop requires one steady action; use one-shot for a sequence of beats')
    out_dir.mkdir(parents=True, exist_ok=True)
    start_mode = start_mode or settings.start_mode
    clips: list[dict] = []
    prev_last: Path | None = None
    for i, beat in enumerate(beats):
        req = VideoRequest(concept=beat, reference_images=list(reference_images), duration_s=settings.clip_seconds,
                           aspect=settings.aspect, resolution=settings.video_resolution, view=view, seed=seed,
                           playback=playback if playback == 'loop' or i == len(beats)-1 else None)
        if i == 0:
            if start_mode == "first_frame" and start_frame is not None:
                req.first_frame = start_frame
        else:
            req.first_frame = prev_last
        out = out_dir / f"clip_{i:02d}.mp4"
        res = provider.generate(req, out)
        info = probe(settings, out)
        last = extract_last_frame(settings, out, out_dir / f"last_{i:02d}.png")
        clips.append({"index": i, "beat": beat, "path": str(out), "last_frame": str(last), "provider": res.provider,
                      "endpoint": res.endpoint, "request": res.request, "elapsed_s": round(res.elapsed_s, 1), **info})
        prev_last = last
    full = out_dir / "full.mp4"
    if len(clips) == 1:
        full = Path(clips[0]["path"])
    else:
        concat_videos(settings, [Path(c["path"]) for c in clips], full, fps=settings.out_fps)
    return {"clips": clips, "full": str(full), "total_duration": sum(c["duration"] for c in clips),
            "playback": {"requested": playback, "validated": False}}
