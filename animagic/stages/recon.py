"""Video -> 4D mesh post-processing: normalise backend outputs into a vertex cache on the rig's own topology."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .. import vcache
from ..blender_runner import run_script
from ..config import Settings
from ..rig import RigData


@dataclass
class ReconOutput:
    kind: str          # "glb_morphs" (R-DMesh GLB with per-frame morph targets) | "cache" (vertex cache .npz)
    path: Path
    meta: dict


def align_cache_to_rig(raw: dict, rig: RigData) -> tuple[np.ndarray, dict]:
    """Map a cache on arbitrary topology onto the rig's vertex order via nearest rest-pose vertex."""
    basis = raw.get("basis")
    if basis is None:
        basis = raw["verts"][0]
    basis = vcache.to_zup(np.asarray(basis, np.float64), raw["up"])
    verts = vcache.to_zup(raw["verts"].astype(np.float64), raw["up"])
    d, idx = cKDTree(basis).query(rig.verts_world)
    diag = rig.diag or 1.0
    return verts[:, idx], {"corr_mean": float(d.mean() / diag), "corr_max": float(d.max() / diag),
                           "source_verts": int(basis.shape[0]), "identity": bool(np.array_equal(idx, np.arange(len(idx))))}


def drop_duplicate_first_frame(verts: np.ndarray, diag: float, tol: float = 1e-4) -> tuple[np.ndarray, bool]:
    if verts.shape[0] >= 2:
        d = np.linalg.norm(verts[0] - verts[1], axis=1).mean() / (diag or 1.0)
        if d < tol:
            return verts[1:], True
    return verts, False


def output_to_cache(settings: Settings, output: ReconOutput, rig: RigData, clip_duration: float, out_npz: Path,
                    log_dir: Path | None = None) -> dict:
    if output.kind == "glb_morphs":
        tmp = out_npz.with_name(out_npz.stem + "_raw.npz")
        # fps is provisional here; recomputed from the frame count and clip duration below
        run_script(settings, "morph_glb_to_cache", log_path=(log_dir / "morph_glb_to_cache.log") if log_dir else None,
                   input=str(output.path), out=str(tmp), fps=1.0)
        raw = vcache.load(tmp)
    elif output.kind == "cache":
        raw = vcache.load(output.path)
    else:
        raise ValueError(f"unknown recon output kind {output.kind}")
    verts, corr = align_cache_to_rig(raw, rig)
    verts, dropped = drop_duplicate_first_frame(verts, rig.diag)
    T = verts.shape[0]
    fps = (T - 1) / clip_duration if T > 1 and clip_duration > 0 else settings.out_fps
    verts_out = vcache.resample(verts.astype(np.float32), fps, settings.out_fps, duration=clip_duration)
    vcache.save(out_npz, verts_out, rig.faces, fps=settings.out_fps, up="z", objects=rig.objects)
    return {"path": str(out_npz), "frames_raw": T, "fps_raw": fps, "frames": int(verts_out.shape[0]),
            "fps": settings.out_fps, "dropped_duplicate_first": dropped, **corr, **output.meta}


def concat_caches(paths: list[Path], out_npz: Path) -> dict:
    caches = [vcache.load(p) for p in paths]
    parts = [caches[0]["verts"]] + [c["verts"][1:] for c in caches[1:]]
    verts = np.concatenate(parts, axis=0)
    vcache.save(out_npz, verts, caches[0]["faces"], fps=caches[0]["fps"], up=caches[0]["up"], objects=caches[0]["objects"])
    return {"path": str(out_npz), "frames": int(verts.shape[0]), "fps": caches[0]["fps"], "n_clips": len(paths)}
