"""Decide skeletal vs vertex-cache tier by comparing two vertex sequences of the same asset."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree

from .. import vcache


@dataclass
class RouteReport:
    mode: str
    method: str
    threshold: float
    mean: float            # decision metric: per-part rigidity error of the 4D mesh (or FK error when no rig given)
    p95: float
    max: float
    frames_compared: int
    per_frame: list[float]
    fk_error_mean: float | None = None   # absolute error of the skeletal bake vs the 4D mesh (reported, not decisive)
    fk_error_max: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def route(rig, recon: dict, skeletal_bake: dict, threshold: float) -> RouteReport:
    """Skeletal if the 4D mesh moves rigidly per body part; the absolute FK error is reported alongside.

    Reconstruction models drift the relative placement of parts (R-DMesh pulled a head 12% toward the body
    in testing) while keeping each part rigid. A bone-length-preserving skeletal fit cannot and should not
    reproduce that drift, so absolute vertex error would wrongly reject articulated motion.
    """
    from .fit import part_rigidity

    verts = vcache.to_zup(recon["verts"], recon["up"]).astype(np.float64)
    rigidity = part_rigidity(rig, verts)
    fk = compare(skeletal_bake, recon, threshold)
    mean = float(rigidity.mean())
    p95 = float(np.percentile(rigidity, 95))
    return RouteReport(mode="skeletal" if p95 <= threshold else "vertex_cache", method="part_rigidity_p95",
                       threshold=threshold, mean=mean, p95=p95, max=float(rigidity.max()),
                       frames_compared=int(len(rigidity)), per_frame=[round(float(x), 5) for x in rigidity],
                       fk_error_mean=fk.mean, fk_error_max=fk.max)


def compare(a: dict, b: dict, threshold: float, max_chamfer_frames: int = 48) -> RouteReport:
    """a, b: vertex caches (dicts from vcache.load). Errors are normalised by b's bbox diagonal."""
    va = vcache.to_yup(a["verts"], a["up"]).astype(np.float64)
    vb = vcache.to_yup(b["verts"], b["up"]).astype(np.float64)
    T = min(va.shape[0], vb.shape[0])
    va, vb = va[:T], vb[:T]
    diag = vcache.bbox_diagonal(vb[0]) or 1.0
    per_frame: list[float] = []
    if va.shape[1] == vb.shape[1]:
        method = "correspondence"
        err = np.linalg.norm(va - vb, axis=2)  # (T,V)
        per_frame = list((err.mean(1) / diag).astype(float))
    else:
        method = "chamfer"
        step = max(1, T // max_chamfer_frames)
        for t in range(0, T, step):
            d_ab = cKDTree(vb[t]).query(va[t])[0]
            d_ba = cKDTree(va[t]).query(vb[t])[0]
            per_frame.append(float((d_ab.mean() + d_ba.mean()) / 2.0 / diag))
    pf = np.array(per_frame)
    mean = float(pf.mean())
    return RouteReport(mode="skeletal" if mean <= threshold else "vertex_cache", method=method, threshold=threshold,
                       mean=mean, p95=float(np.percentile(pf, 95)), max=float(pf.max()),
                       frames_compared=len(per_frame), per_frame=[round(x, 5) for x in per_frame])
