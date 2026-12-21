"""Backend that calls the deployed Modal app (animagic/remote/modal_app.py)."""
from __future__ import annotations

from pathlib import Path

from ..config import Settings
from ..stages.recon import ReconOutput


class ModalBackend:
    name = "modal"

    def __init__(self, settings: Settings):
        import modal
        self.settings = settings
        app = settings.modal_app_name
        try:
            self.rig_fn = modal.Function.from_name(app, "rig")
            self.recon_fn = modal.Function.from_name(app, "recon")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Modal app '{app}' not found. Run `animagic modal-deploy` first. ({exc})") from exc

    def rig(self, mesh: Path, out_dir: Path, *, use_skeleton: bool = False, log_dir: Path | None = None) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "rigged.glb"
        result = self.rig_fn.remote(mesh.read_bytes(), mesh.name, use_skeleton)
        out.write_bytes(result["glb"])
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "modal_rig.log").write_text(result.get("log", ""))
        return out

    def recon(self, video: Path, mesh: Path, out_dir: Path, *, seed: int, n_frames: int, duration: float,
              concept: str = "", rig_data: Path | None = None, log_dir: Path | None = None) -> ReconOutput:
        out_dir.mkdir(parents=True, exist_ok=True)
        result = self.recon_fn.remote(video.read_bytes(), mesh.read_bytes(), mesh.stem,
                                      {"seed": seed, "n_frames": n_frames, "matte": True})
        out = out_dir / "rdmesh.glb"
        out.write_bytes(result["glb"])
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "modal_recon.log").write_text(result.get("log", ""))
        return ReconOutput(kind="glb_morphs", path=out, meta={"remote_seconds": result.get("seconds")})
