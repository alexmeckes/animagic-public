"""GPU-stage backends: `rig` (mesh -> rigged GLB) and `recon` (video + mesh -> 4D mesh)."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..config import Settings
from ..stages.recon import ReconOutput


class Backend(Protocol):
    name: str

    def rig(self, mesh: Path, out_dir: Path, *, use_skeleton: bool = False, log_dir: Path | None = None) -> Path: ...

    def recon(self, video: Path, mesh: Path, out_dir: Path, *, seed: int, n_frames: int, duration: float,
              concept: str = "", rig_data: Path | None = None, log_dir: Path | None = None) -> ReconOutput: ...

    def track(self, video: Path, queries: Path, out_dir: Path, *, max_width: int = 1280, log_dir: Path | None = None,
              **context) -> Path: ...


def get_backend(settings: Settings, name: str | None = None) -> Backend:
    name = name or settings.backend
    if name == "mock":
        from .mock import MockBackend
        return MockBackend(settings)
    if name == "modal":
        from .modal_backend import ModalBackend
        return ModalBackend(settings)
    if name == "runpod":
        from .runpod_backend import RunPodBackend
        return RunPodBackend(settings)
    raise ValueError(f"unknown backend {name}")
