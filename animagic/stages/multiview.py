"""Second view from a ReCamMaster re-shoot, and the two-view skeleton solve."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..camera import PinholeCamera
from ..config import Settings
from ..media import probe, resample_to_frames
from ..rig import RigData
from .ik import IKResult, solve_ik_views
from .reshoot import CROP_H, CROP_W, crop_params, custom_arc, frame_map, source_pixels_to_crop

RECAM_FRAMES = 81


def requested_angles(angle_deg: float, ramp_frames: int, n: int = RECAM_FRAMES, sign: float = 1.0) -> np.ndarray:
    return sign * np.radians(angle_deg) * np.minimum(1.0, np.arange(n) / max(ramp_frames, 1))


def reshoot_view(settings: Settings, backend, *, video: Path, prompt: str, out_dir: Path, source_params: dict,
                 queries: dict, angle_deg: float = 70.0, ramp_frames: int = 16, side: str = "left",
                 preset_json: Path | None = None, log=print) -> dict:
    """Re-shoot `video` along an orbit and track the same vertices in it. Returns the tracking + camera setup."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rs = resample_to_frames(settings, video, out_dir / "input_81.mp4", RECAM_FRAMES)
    cams = json.load(open(preset_json or Path(__file__).parents[1] / "remote" / "recam_cameras.json"))
    base = "cam09" if side == "left" else "cam10"
    cam_id = 11 if side == "left" else 12
    custom = {f"cam{cam_id}": custom_arc(cams, base, angle_deg, ramp_frames=ramp_frames)}
    log(f"re-shooting {video.name}: {angle_deg} deg {side} arc over {ramp_frames} frames")
    shot = backend.reshoot(rs["path"], prompt, cam_id, out_dir, custom_cams=custom, log_dir=out_dir)
    return track_reshot_view(settings, backend, shot=shot, out_dir=out_dir, source_params=source_params, queries=queries,
                             angle_deg=angle_deg, ramp_frames=ramp_frames, side=side, source_frames=rs["n_frames"])


def track_reshot_view(settings: Settings, backend, *, shot: Path, out_dir: Path, source_params: dict, queries: dict,
                      angle_deg: float, ramp_frames: int, side: str, source_frames: int = RECAM_FRAMES) -> dict:
    """Track the source's frame-0 vertices in an already re-shot video and package it as a second view."""
    info = probe(settings, shot)
    cp = crop_params(source_params)
    crop = cp["_crop"]
    # queries: the source frame-0 projections, mapped into the crop (frame 0 of the re-shoot is the source view)
    q_px = source_pixels_to_crop(queries["pixels"], crop)
    inside = (q_px[:, 0] >= 0) & (q_px[:, 0] < CROP_W) & (q_px[:, 1] >= 0) & (q_px[:, 1] < CROP_H)
    q = out_dir / "queries_view2.npz"
    np.savez(q, pixels=q_px[inside].astype(np.float32), vert_idx=queries["vert_idx"][inside], t=np.zeros(int(inside.sum()), np.float32))
    tr = np.load(backend.track(shot, q, out_dir / "track", max_width=max(info["width"], CROP_W)))
    sx, sy = info["width"] / CROP_W, info["height"] / CROP_H
    tracks = tr["tracks"].astype(np.float64) / np.array([sx, sy])
    return {"video": str(shot), "frames": int(tracks.shape[0]), "tracks": tracks, "visibility": tr["visibility"],
            "vert_idx": queries["vert_idx"][inside], "crop": crop, "angle_deg": angle_deg, "ramp_frames": ramp_frames,
            "side": side, "source_frames": source_frames, "visible_fraction": float((tr["visibility"] >= 0.5).mean())}


def two_view_solve(rig: RigData, source_params: dict, view1: dict, view2: dict, n_source_frames: int, fps: float,
                   out_bvh: Path, *, iters: int = 400, view2_weight: float = 1.0, log=None) -> IKResult:
    """view1: {"vert_idx","tracks","visibility"} in the source camera over all frames; view2: output of reshoot_view."""
    cam1 = PinholeCamera.from_blender(source_params)
    cp = crop_params(source_params)
    crop = cp["_crop"]
    cam_crop = cam1.cropped(crop["scale"], crop["offset_x"], crop["offset_y"], CROP_W, CROP_H)
    center = rig.verts_world.mean(0)
    sign = 1.0 if view2["side"] == "left" else -1.0
    angles = requested_angles(view2["angle_deg"], view2["ramp_frames"], view2["tracks"].shape[0], sign)
    cams2 = [cam_crop.orbited(center, np.array([0, 0, 1.0]), float(a)) for a in angles]
    views = [dict(cams=cam1, vert_idx=view1["vert_idx"], tracks=view1["tracks"], visibility=view1["visibility"],
                  frame_map=np.arange(view1["tracks"].shape[0]), learn_camera=False),
             dict(cams=cams2, vert_idx=view2["vert_idx"], tracks=view2["tracks"], visibility=view2["visibility"],
                  frame_map=frame_map(n_source_frames, view2["tracks"].shape[0]), learn_camera=True,
                  orbit_angles=angles, center=center, weight=view2_weight)]
    return solve_ik_views(rig, views, n_source_frames, fps, out_bvh, iters=iters, log=log)
