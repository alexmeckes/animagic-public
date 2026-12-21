"""Settings, read from environment / .env (prefix ANIMAGIC_ for pipeline switches; bare names for API keys)."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8",
                                      env_prefix="ANIMAGIC_", extra="ignore")

    runs_dir: Path = Path("runs")
    blender_bin: Path = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    backend: Literal["modal", "runpod", "mock"] = "mock"
    video_provider: Literal["omni", "h3", "h3max", "mock"] = "mock"
    modal_app_name: str = "animagic"

    # video
    clip_seconds: int = 8
    aspect: Literal["16:9", "9:16"] = "16:9"
    start_mode: Literal["first_frame", "reference"] = "first_frame"
    video_view: Literal["auto", "three_quarter", "side", "front", "back"] = "auto"  # camera of the first frame / preview
    video_resolution: str | None = None  # provider default when None
    render_width: int = 1280
    render_height: int = 720

    # Character-specific experimental anatomy; no implicit solver-default promotion.
    character_profile: Path | None = None
    measurement_profile: Path | None = None  # hash-bound collision/visible-surface evidence
    action_prior: Path | None = None  # opt-in independent cyclic action exemplar

    # motion recovery
    motion_source: Literal["track", "rdmesh", "mocapanything"] = "track"
    mocap_config: Path | None = None  # explicit local inference runtime/input contract
    track_max_points: int = 2500
    track_max_width: int = 1280
    track_reseed_rounds: int = 1     # extra tracking rounds seeded on parts hidden in frame 0
    track_reseed_every: int = 24     # frames between re-seed points
    track_reseed_max: int = 1500     # new points per round
    ik_iters: int = 300
    motion_prior: Literal["none", "rdmesh"] = "none"   # rdmesh: run R-DMesh (no-jump) and use it as a 3D prior in the IK
    prior_weight: float = 8.0
    contact_weight: float = 0.0
    cut_smooth_frames: int = 10
    two_pass: bool = True            # solve, derive per-point weights + hinge axes from the result, re-solve
    hinge_weight: float = 2.0
    pass2_weights: Literal["global", "part", "none"] = "global"  # IRLS point weights: vs the whole character or vs the point's own part
    pass2_reassign: bool = False     # drop track-frames that the first solve shows jumped to another body part
    locomotion_view: str = "side_high"   # camera for locomotion concepts (side_high = side view from 30 deg above: both legs visible)
    seed_margin: float = 0.012       # do not seed tracks within this fraction of the character height of another limb's silhouette
    track_colour_filter: bool = True # with the tracking texture: drop track-frames whose pixel colour is not the part's own
    hard_track_rejections: bool = False  # experimental: preserve explicit filter masks through IK; pending fidelity acceptance
    track_dedupe: bool = True        # drop far-limb tracks that merely duplicate the near limb's trajectory
    cleanup: Literal["none", "root", "lock", "contact"] = "lock"  # contact: constrained legs + grounded body height (opt-in)
    track_texture: bool = True       # seed the video model with the tracking-friendly render (per-part colours + noise); the
                                     # exported animation still uses the asset's own look, only the intermediate video changes
    track_crop: bool = True          # re-track inside a stabilized crop around the character (CoTracker works at 512x384 internally)
    track_crop_margin: float = 0.15  # crop margin as a fraction of the character's extent
    reshoot: bool = False            # add a second view via ReCamMaster (orbit re-shoot) to the skeletal solve
    reshoot_angle: float = 45.0
    reshoot_ramp_frames: int = 80
    reshoot_side: Literal["left", "right"] = "left"
    route_reproj_threshold: float = 0.02   # median reprojection error / character pixel height; above -> vertex cache

    # recon / fit / route
    recon_frames: int = 64          # R-DMesh reads exactly this many frames
    out_fps: int = 24
    route_threshold: float = 0.03   # normalized mean vertex error; above -> vertex cache tier
    fit_iters: int = 3
    max_verts: int = 8000            # decimate source meshes above this (R-DMesh was trained below 8192 vertices)
    allow_unqualified_rig: bool = False  # explicit diagnostic override; never changes the rig report's status
    preview: bool = True
    preview_size: int = 512

    # runpod
    runpod_pod_name: str = "animagic-gpu"
    runpod_image: str = "runpod/pytorch:1.1.0-cu1281-torch280-ubuntu2404"
    runpod_gpu_types: str = "NVIDIA A100 80GB PCIe,NVIDIA A100-SXM4-80GB,NVIDIA H100 PCIe,NVIDIA H100 80GB HBM3"
    runpod_cloud: Literal["SECURE", "COMMUNITY", "ALL"] = "SECURE"
    runpod_volume_gb: int = 100
    runpod_container_disk_gb: int = 40
    runpod_network_volume_id: str | None = None
    runpod_replace_unavailable: bool = False  # requires the same verified network volume
    runpod_agent_port: int = 8000
    runpod_auto_start: bool = False
    runpod_auto_stop: bool = False
    # Explicit opt-in for a deployment with the verified, pinned upstream source.
    runpod_lazy_bpy_start: bool = False

    fal_key: str | None = Field(default=None, validation_alias=AliasChoices("FAL_KEY", "ANIMAGIC_FAL_KEY"))
    minimax_api_key: str | None = Field(default=None,
                                        validation_alias=AliasChoices("MINIMAX_API_KEY", "ANIMAGIC_MINIMAX_API_KEY"))
    runpod_api_key: str | None = Field(default=None,
                                       validation_alias=AliasChoices("RUNPOD_API_KEY", "ANIMAGIC_RUNPOD_API_KEY"))
    hf_token: str | None = Field(default=None, validation_alias=AliasChoices("HF_TOKEN", "ANIMAGIC_HF_TOKEN"))

    @property
    def blender_scripts(self) -> Path:
        return Path(__file__).parent / "blender"


def get_settings(**overrides) -> Settings:
    clean = {k: v for k, v in overrides.items() if v is not None}
    return Settings(**clean)
