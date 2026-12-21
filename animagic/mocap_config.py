"""Configuration for the optional MoCapAnything runtime."""
import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class MocapConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    python: Path
    upstream: Path
    models: Path  # dino/, t5/, weights/video2pos2rot_epoch60.pt; bria/ for RMBG
    device: Literal['auto', 'cpu', 'mps', 'cuda'] = 'auto'
    frames: int = Field(64, ge=16, le=256)
    foreground: Literal['rmbg', 'black-matted', 'masks'] = 'rmbg'
    masks: Path | None = None  # NPZ alpha [T,H,W], matching conditioning video's frames
    conditioning_video: Path | None = None
    cameras: Path | None = None
    video_view: str | None = None
    reference_view: str = 'three_quarter'
    reference_image: Path | None = None  # rest RGBA render paired with reference_view
    decoder: Literal['geometric', 'learned', 'anatomical'] = 'geometric'
    hinges: Path | None = None  # name-based explicit profile; never inferred by index
    contact_recovery: Path | None = None  # optional bounded post-inference root/support solve
    opening_pose: Path | None = None  # phase-limited reference registration, explicit opt-in
    timeout_seconds: int = Field(1800, gt=0)

    @model_validator(mode='after')
    def paired_options(self):
        if (self.foreground == 'masks') != (self.masks is not None):
            raise ValueError('foreground=masks requires masks; other modes must omit masks')
        if (self.decoder == 'anatomical') != (self.hinges is not None):
            raise ValueError('Only anatomical decoding accepts and requires an explicit hinges file')
        if self.opening_pose and not self.contact_recovery:
            raise ValueError('opening_pose currently requires contact_recovery')
        if self.reference_image and not self.cameras:
            raise ValueError('A custom reference image requires its matching cameras file')
        return self


def read_config(path):
    if path is None:
        raise ValueError('mocapanything requires --mocap-config (see docs/mocapanything-pipeline.md)')
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    for key in ('python', 'upstream', 'models', 'masks', 'conditioning_video', 'cameras', 'reference_image', 'hinges', 'contact_recovery', 'opening_pose'):
        if raw.get(key):
            p = Path(raw[key]).expanduser()
            raw[key] = p if p.is_absolute() else path.parent/p
    return MocapConfig.model_validate(raw)
