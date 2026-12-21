"""Concept -> video. Providers: Gemini Omni Flash 1.1 and MiniMax H3 / H3 Max via fal.ai, plus a mock."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx

from ..config import Settings
from ..media import still_to_video

CAMERA_CLAUSE = (
    "Locked-off static camera on a tripod: no camera movement, no pan, no zoom, no cuts, one continuous shot. "
    "The character stays fully inside the frame and centered, with clear margin around the whole body, "
    "seen from a {view} view. Plain uniform light gray studio background, soft even lighting, no props, "
    "no other characters, no text or captions. The motion begins immediately and stays within the frame."
)


@dataclass
class VideoRequest:
    concept: str
    reference_images: list[Path] = field(default_factory=list)
    first_frame: Path | None = None
    last_frame: Path | None = None
    duration_s: int = 8
    aspect: str = "16:9"
    resolution: str | None = None
    view: str = "three-quarter"
    seed: int | None = None
    playback: str | None = None


@dataclass
class VideoResult:
    path: Path
    provider: str
    endpoint: str
    request: dict
    elapsed_s: float


def build_prompt(req: VideoRequest, ref_style: str) -> str:
    if req.playback not in (None, 'loop', 'one-shot'):
        raise ValueError('playback must be loop or one-shot')
    n = len(req.reference_images)
    if req.first_frame is not None:
        subject = ("The character is exactly the one shown in the first frame: same design, colors and proportions.")
    elif n and ref_style == "omni_tags":
        tags = ", ".join(f"<IMAGE_REF_{i}>" for i in range(n))
        subject = (f"The character is exactly the one shown in {tags} (the same character from different angles): "
                   "same design, colors and proportions.")
    elif n:
        tags = ", ".join(f"Image {i + 1}" for i in range(n))
        subject = (f"The character is exactly the one shown in {tags} (the same character from different angles): "
                   "same design, colors and proportions.")
    else:
        subject = ""
    concept = req.concept.strip().rstrip(".")
    ending = ''
    if req.playback == 'loop':
        ending = ('After a brief lead-in, sustain at least three complete cycles of the same steady motion. '
                  'Keep gait, direction, rhythm and speed consistent through the middle of the clip. '
                  'No stopping, turning, extra steps or change of action during those cycles. '
                  'The middle cycles will be extracted for seamless repeat playback.')
    elif req.playback == 'one-shot':
        ending = ('Perform the action once with a clear beginning and ending. Finish the action fully, '
                  'decelerate naturally to a stable resting pose, and hold that settled pose for the final second. '
                  'Do not restart the action or cut off while still moving.')
    return f"{subject} {concept}. {CAMERA_CLAUSE.format(view=req.view)} {ending}".strip()


class VideoProvider(Protocol):
    name: str

    def generate(self, req: VideoRequest, out: Path) -> VideoResult: ...


FAL_MODELS = {
    "omni": dict(ref="google/gemini-omni-flash/v1.1/reference-to-video",
                 i2v="google/gemini-omni-flash/v1.1/image-to-video",
                 ref_key="image_urls", ref_style="omni_tags", res_default="720p", duration=(3, 10),
                 aspects={"16:9", "9:16"}, seed=False),
    "h3": dict(ref="minimax/h3/reference-to-video", i2v="minimax/h3/image-to-video",
               ref_key="reference_image_urls", ref_style="numbered", res_default="768P", duration=(5, 15),
               aspects={"adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"}, seed=True),
    "h3max": dict(ref="minimax/h3-max/reference-to-video", i2v="minimax/h3-max/image-to-video",
                  ref_key="reference_image_urls", ref_style="numbered", res_default="768P", duration=(5, 15),
                  aspects={"adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"}, seed=True),
}


class FalProvider:
    def __init__(self, settings: Settings, model: str):
        if model not in FAL_MODELS:
            raise ValueError(f"unknown fal model {model}")
        if not settings.fal_key:
            raise RuntimeError("FAL_KEY is not set (put it in .env)")
        os.environ.setdefault("FAL_KEY", settings.fal_key)
        self.settings = settings
        self.model = model
        self.spec = FAL_MODELS[model]
        self.name = f"fal:{model}"

    def _upload(self, path: Path) -> str:
        import fal_client
        return fal_client.upload_file(str(path))

    def generate(self, req: VideoRequest, out: Path) -> VideoResult:
        import fal_client
        spec = self.spec
        lo, hi = spec["duration"]
        duration = int(min(hi, max(lo, req.duration_s)))
        aspect = req.aspect if req.aspect in spec["aspects"] else ("16:9" if "16:9" in spec["aspects"] else "adaptive")
        args: dict = {"prompt": build_prompt(req, spec["ref_style"]), "duration": duration, "aspect_ratio": aspect,
                      "resolution": req.resolution or spec["res_default"]}
        if req.first_frame is not None:
            endpoint = spec["i2v"]
            args["image_url"] = self._upload(req.first_frame)
            if req.last_frame is not None:
                args["end_image_url"] = self._upload(req.last_frame)
        else:
            endpoint = spec["ref"]
            args[spec["ref_key"]] = [self._upload(p) for p in req.reference_images[:9]]
        if spec["seed"] and req.seed is not None:
            args["seed"] = int(req.seed)
        t0 = time.time()
        result = fal_client.subscribe(endpoint, arguments=args, with_logs=False)
        url = result["video"]["url"]
        out.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", url, timeout=600, follow_redirects=True) as r:
            r.raise_for_status()
            with open(out, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        logged = {k: (v if k not in ("image_url", "end_image_url", spec["ref_key"]) else "<uploaded>") for k, v in args.items()}
        logged["video_url"] = url
        return VideoResult(path=out, provider=self.name, endpoint=endpoint, request=logged, elapsed_s=time.time() - t0)


class MockProvider:
    """Loops a still frame for the requested duration. Exercises all file plumbing without spending money."""
    name = "mock"

    def __init__(self, settings: Settings):
        self.settings = settings

    def generate(self, req: VideoRequest, out: Path) -> VideoResult:
        src = req.first_frame or (req.reference_images[0] if req.reference_images else None)
        if src is None:
            raise RuntimeError("mock provider needs a first frame or a reference image")
        t0 = time.time()
        still_to_video(self.settings, Path(src), out, seconds=req.duration_s, fps=24)
        return VideoResult(path=out, provider=self.name, endpoint="mock", elapsed_s=time.time() - t0,
                           request={"prompt": build_prompt(req, "none"), "duration": req.duration_s})


def get_provider(settings: Settings, name: str | None = None) -> VideoProvider:
    name = name or settings.video_provider
    if name == "mock":
        return MockProvider(settings)
    return FalProvider(settings, name)
