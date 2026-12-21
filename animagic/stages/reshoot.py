"""Second camera view of an existing clip via ReCamMaster (video re-camera, Wan2.1-1.3B based).

ReCamMaster consumes exactly 81 frames (center-cropped to 832x480) and a per-frame camera trajectory relative
to frame 0, given in its own matrix convention (row-vector 4x4, translation in the last row, centimetres).
Its presets only arc 30 degrees, so we extrapolate a preset's circle to a larger angle: `custom_arc` writes
extra entries (cam11..) into its camera_extrinsics.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CROP_W, CROP_H = 832, 480


def parse_matrix(s: str) -> np.ndarray:
    rows = re.findall(r"\[([^\]]+)\]", s)
    return np.array([[float(x) for x in r.split()] for r in rows])


def format_matrix(m: np.ndarray) -> str:
    return " ".join("[" + " ".join(f"{v:.6g}" for v in row) + "]" for row in m)


def _std(raw: np.ndarray) -> np.ndarray:
    """raw (row-vector form, translation in last row) -> standard column form."""
    return raw.T.copy()


def _raw(std: np.ndarray) -> np.ndarray:
    return std.T.copy()


def custom_arc(cam_json: dict, base_cam: str, angle_deg: float, ramp_frames: int = 80, n_frames: int = 81) -> dict:
    """Extrapolate a preset arc to `angle_deg`, reached at `ramp_frames` and held afterwards. Returns {frame: matrix str}."""
    poses = [_std(parse_matrix(cam_json[f"frame{i}"][base_cam])) for i in range(n_frames)]
    P0, P1 = poses[0], poses[-1]
    rel = np.linalg.inv(P0) @ P1                     # motion from frame 0 to frame 80 in the frame-0 camera frame
    R, t = rel[:3, :3], rel[:3, 3]
    rv = Rotation.from_matrix(R).as_rotvec()
    theta = np.linalg.norm(rv)
    axis = rv / theta
    # rotation centre c (in frame-0 coordinates): (I - R) c = t, solved in the plane perpendicular to the axis
    A = np.eye(3) - R
    c, *_ = np.linalg.lstsq(A, t, rcond=None)
    out = {}
    target = np.radians(angle_deg)
    for i in range(n_frames):
        s = min(1.0, i / max(ramp_frames, 1))
        ang = target * s
        Ri = Rotation.from_rotvec(axis * ang).as_matrix()
        Ti = np.eye(4)
        Ti[:3, :3] = Ri
        Ti[:3, 3] = c - Ri @ c
        out[f"frame{i}"] = format_matrix(_raw(P0 @ Ti))
    return out


def crop_params(source_params: dict) -> dict:
    """Camera parameters of ReCamMaster's frame 0 (= the source view after its resize + center crop)."""
    W, H = source_params["resolution"]
    scale = max(CROP_W / W, CROP_H / H)
    rw, rh = round(W * scale), round(H * scale)
    p = dict(source_params)
    p["resolution"] = [CROP_W, CROP_H]
    p["_crop"] = {"scale": scale, "offset_x": (rw - CROP_W) / 2.0, "offset_y": (rh - CROP_H) / 2.0}
    return p


def source_pixels_to_crop(px: np.ndarray, crop: dict) -> np.ndarray:
    return px * crop["scale"] - np.array([crop["offset_x"], crop["offset_y"]])


def crop_pixels_to_source(px: np.ndarray, crop: dict) -> np.ndarray:
    return (px + np.array([crop["offset_x"], crop["offset_y"]])) / crop["scale"]


def frame_map(n_source: int, n: int = 81) -> np.ndarray:
    """Source frame index for each of the n uniformly resampled frames."""
    return np.round(np.linspace(0, n_source - 1, n)).astype(int)
