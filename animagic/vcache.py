"""Vertex cache container: a (T, V, 3) vertex sequence plus fixed topology.

numpy-only so it can be used inside Blender. Stored as .npz with keys:
verts (T,V,3) float32, faces (F,3) int32, fps float, up 'y'|'z', objects json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save(path: str | Path, verts: np.ndarray, faces: np.ndarray, fps: float, up: str,
         objects: list[dict] | None = None, extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        verts=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32).reshape(-1, 3),
        fps=np.float64(fps),
        up=np.str_(up),
        objects=np.str_(json.dumps(objects or [])),
    )
    for k, v in (extra or {}).items():
        arrays[k] = np.asarray(v)
    np.savez_compressed(path, **arrays)
    return path


def load(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        out = {
            "verts": z["verts"],
            "faces": z["faces"],
            "fps": float(z["fps"]),
            "up": str(z["up"]),
            "objects": json.loads(str(z["objects"])),
        }
        for k in z.files:
            if k not in out:
                out[k] = z[k]
        return out


def resample(verts: np.ndarray, src_fps: float, dst_fps: float, duration: float | None = None) -> np.ndarray:
    """Linear temporal resampling of a (T, V, 3) sequence."""
    T = verts.shape[0]
    if T < 2 or abs(src_fps - dst_fps) < 1e-9:
        return verts
    dur = duration if duration is not None else (T - 1) / src_fps
    n_out = max(2, int(round(dur * dst_fps)) + 1)
    t_out = np.linspace(0.0, (T - 1), n_out)
    i0 = np.floor(t_out).astype(int).clip(0, T - 1)
    i1 = np.minimum(i0 + 1, T - 1)
    a = (t_out - i0)[:, None, None].astype(verts.dtype)
    return verts[i0] * (1 - a) + verts[i1] * a


def to_yup(v: np.ndarray, up: str) -> np.ndarray:
    """Blender Z-up (x,y,z) -> glTF Y-up (x, z, -y)."""
    if up == "y":
        return v
    out = v[..., [0, 2, 1]].copy()
    out[..., 2] *= -1
    return out


def to_zup(v: np.ndarray, up: str) -> np.ndarray:
    """glTF Y-up (x,y,z) -> Blender Z-up (x, -z, y)."""
    if up == "z":
        return v
    out = v[..., [0, 2, 1]].copy()
    out[..., 1] *= -1
    return out


def bbox_diagonal(v: np.ndarray) -> float:
    v = v.reshape(-1, 3)
    return float(np.linalg.norm(v.max(0) - v.min(0)))
