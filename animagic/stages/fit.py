"""Fit the rig's skeleton to a per-vertex 4D mesh with linear blend skinning.

Per frame: weighted Kabsch initialisation of every bone's world-space delta transform, a few
sweeps of block-coordinate refinement under the LBS model, then projection onto the bone
hierarchy (child pivots follow parent FK so bone lengths are preserved). The result is a BVH
in armature space (Blender Z-up) that blender/apply_bvh.py applies with world-space deltas.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .. import bvh as bvhlib
from ..rig import RigData


@dataclass
class FitResult:
    bvh_path: Path
    n_frames: int
    fps: float
    residual_mean: float
    residual_p95: float
    residual_max: float
    per_frame: list[float]
    fitted_world: np.ndarray  # (T,V,3)


def _kabsch(P: np.ndarray, Q: np.ndarray, w: np.ndarray):
    sw = float(w.sum())
    if sw < 1e-12:
        return np.eye(3), P.mean(0), Q.mean(0)
    wn = w / sw
    pbar = wn @ P
    qbar = wn @ Q
    H = ((P - pbar) * wn[:, None]).T @ (Q - qbar)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, pbar, qbar


def bone_transform(rest: np.ndarray, head: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (rest - head) @ R.T + head + t


def lbs(rest: np.ndarray, W: np.ndarray, heads: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rest)
    for b in range(len(heads)):
        wb = W[:, b]
        if wb.max() <= 0:
            continue
        out += wb[:, None] * bone_transform(rest, heads[b], R[b], t[b])
    return out


def _t_from_centroids(R: np.ndarray, pbar: np.ndarray, qbar: np.ndarray, head: np.ndarray) -> np.ndarray:
    return qbar - R @ (pbar - head) - head


def fit_frame(rig: RigData, target: np.ndarray, iters: int = 3, min_w: float = 0.05, project: bool = True):
    rest, W, heads = rig.verts_arm, rig.weights, rig.heads
    B = rig.n_bones
    R = np.tile(np.eye(3), (B, 1, 1))
    t = np.zeros((B, 3))
    active = W.sum(0) > 1e-6
    for b in np.where(active)[0]:
        Rb, pbar, qbar = _kabsch(rest, target, W[:, b])
        R[b] = Rb
        t[b] = _t_from_centroids(Rb, pbar, qbar, heads[b])
    cur = lbs(rest, W, heads, R, t)
    for _ in range(iters):
        for b in np.where(active)[0]:
            wb = W[:, b]
            mask = wb > min_w
            if mask.sum() < 3:
                continue
            old = bone_transform(rest, heads[b], R[b], t[b])
            others = cur[mask] - wb[mask, None] * old[mask]
            Qb = (target[mask] - others) / wb[mask, None]
            Rb, pbar, qbar = _kabsch(rest[mask], Qb, wb[mask] ** 2)
            tb = _t_from_centroids(Rb, pbar, qbar, heads[b])
            new = bone_transform(rest, heads[b], Rb, tb)
            cur += wb[:, None] * (new - old)
            R[b], t[b] = Rb, tb
    if not project:
        return R, t, lbs(rest, W, heads, R, t)
    # hierarchy projection: pivots follow parent FK, inactive bones inherit parent rotation
    for b in range(B):
        p = int(rig.parents[b])
        if p < 0:
            if not active[b]:
                R[b] = np.eye(3)
                t[b] = 0.0
            continue
        if not active[b]:
            R[b] = R[p]
        pivot = R[p] @ (heads[b] - heads[p]) + heads[p] + t[p]
        t[b] = pivot - heads[b]
    fitted = lbs(rest, W, heads, R, t)
    return R, t, fitted


def build_bvh(rig: RigData, R_all: np.ndarray, t_all: np.ndarray, fps: float) -> bvhlib.Bvh:
    B = rig.n_bones
    joints: list[bvhlib.Joint] = []
    for b in range(B):
        p = int(rig.parents[b])
        off = rig.heads[b] - (rig.heads[p] if p >= 0 else 0.0)
        ch = (["Xposition", "Yposition", "Zposition", "Zrotation", "Yrotation", "Xrotation"] if p < 0
              else ["Zrotation", "Yrotation", "Xrotation"])
        joints.append(bvhlib.Joint(name=rig.bone_names[b], offset=np.asarray(off, float), channels=ch,
                                   parent=p if p >= 0 else None))
    for b in range(B):
        p = int(rig.parents[b])
        if p >= 0:
            joints[p].children.append(b)
    has_child = set(int(p) for p in rig.parents if p >= 0)
    for b in range(B):
        if b not in has_child:
            joints.append(bvhlib.Joint(name=rig.bone_names[b] + "_end", offset=np.asarray(rig.tails[b] - rig.heads[b], float),
                                       channels=[], parent=b, end_site=True))
            joints[b].children.append(len(joints) - 1)
    n_ch = bvhlib.assign_channel_starts(joints)
    T = R_all.shape[0]
    motion = np.zeros((T, n_ch))
    for t in range(T):
        for b in range(B):
            j = joints[b]
            p = int(rig.parents[b])
            local = R_all[t, b] if p < 0 else R_all[t, p].T @ R_all[t, b]
            eul = Rotation.from_matrix(local).as_euler("ZYX", degrees=True)
            base = j.chan_start
            if p < 0:
                motion[t, base:base + 3] = rig.heads[b] + t_all[t, b]
                base += 3
            motion[t, base:base + 3] = eul
    return bvhlib.Bvh(joints=joints, frame_time=1.0 / fps, motion=motion)


def part_rigidity(rig: RigData, verts_world: np.ndarray, min_part: int = 8) -> np.ndarray:
    """Per-frame deviation of each vertex from the best rigid motion of its part, in units of the part's own
    rest bounding-box diagonal (vertex-weighted mean over parts).

    Parts are the dominant-bone vertex sets. Articulated motion leaves parts rigid (small value) whereas
    squash, stretch, melt and twist deform them (large value). Robust to placement drift of the
    reconstruction because every part gets its own free rigid transform.
    """
    rest = rig.verts_world
    dom = rig.weights.argmax(1)
    parts = [np.where(dom == b)[0] for b in range(rig.n_bones)]
    parts = [ix for ix in parts if len(ix) >= min_part]
    pdiag = [max(float(np.linalg.norm(rest[ix].max(0) - rest[ix].min(0))), 1e-9) for ix in parts]
    out = np.zeros(verts_world.shape[0])
    for f in range(verts_world.shape[0]):
        tot = 0.0
        n = 0
        for ix, pd in zip(parts, pdiag):
            R, pbar, qbar = _kabsch(rest[ix], verts_world[f][ix], np.ones(len(ix)))
            fit = (rest[ix] - pbar) @ R.T + qbar
            tot += float(np.linalg.norm(fit - verts_world[f][ix], axis=1).sum()) / pd
            n += len(ix)
        out[f] = tot / max(n, 1)
    return out


def anchor_to_rest(rig: RigData, verts_world: np.ndarray, iters: int = 3) -> tuple[np.ndarray, dict]:
    """Calibrate a 4D mesh so that its first frame becomes the rest pose.

    When the driving video starts from the rest-pose render, frame 0 of the reconstruction should equal the
    rest mesh; any per-part offset there is reconstruction drift (R-DMesh moved a head 12% toward the body in
    testing) and is constant over the clip. Fit free per-bone rigid transforms to frame 0 and apply their
    inverses, blended by skin weights, to every frame.
    """
    rest, W, heads = rig.verts_arm, rig.weights, rig.heads
    target0 = rig.world_to_arm(verts_world[0].astype(np.float64))
    R0, t0, _ = fit_frame(rig, target0, iters=iters, project=False)
    B = rig.n_bones
    inv = np.zeros_like(verts_world, dtype=np.float64)
    for f in range(verts_world.shape[0]):
        u = rig.world_to_arm(verts_world[f].astype(np.float64))
        acc = np.zeros_like(u)
        for b in range(B):
            wb = W[:, b]
            if wb.max() <= 0:
                continue
            acc += wb[:, None] * ((u - heads[b] - t0[b]) @ R0[b] + heads[b])  # R0^T applied as right-multiply
        inv[f] = rig.arm_to_world(acc)
    diag = rig.diag or 1.0
    shifts = np.linalg.norm(t0, axis=1) / diag
    angles = np.degrees(np.arccos(np.clip((np.trace(R0, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    active = W.sum(0) > 1e-6
    stats = {"frame0_drift_mean": float(shifts[active].mean()), "frame0_drift_max": float(shifts[active].max()),
             "frame0_rot_max_deg": float(angles[active].max()),
             "residual_after": float(np.linalg.norm(inv[0] - rig.verts_world, axis=1).mean() / diag)}
    return inv.astype(np.float32), stats


def fit_skeleton(rig: RigData, target_world: np.ndarray, fps: float, out_bvh: Path, iters: int = 3) -> FitResult:
    T = target_world.shape[0]
    if target_world.shape[1] != rig.verts_arm.shape[0]:
        raise ValueError(f"target has {target_world.shape[1]} verts, rig has {rig.verts_arm.shape[0]}")
    diag = rig.diag
    R_all = np.zeros((T, rig.n_bones, 3, 3))
    t_all = np.zeros((T, rig.n_bones, 3))
    fitted = np.zeros_like(target_world)
    per_frame: list[float] = []
    for f in range(T):
        target = rig.world_to_arm(target_world[f].astype(np.float64))
        R, t, fit = fit_frame(rig, target, iters=iters)
        R_all[f], t_all[f] = R, t
        fitted[f] = rig.arm_to_world(fit)
        err = np.linalg.norm(fit - target, axis=1)
        per_frame.append(float(err.mean() / diag))
    bvh = build_bvh(rig, R_all, t_all, fps)
    out_bvh.parent.mkdir(parents=True, exist_ok=True)
    bvhlib.write(bvh, out_bvh)
    pf = np.array(per_frame)
    return FitResult(bvh_path=out_bvh, n_frames=T, fps=fps, residual_mean=float(pf.mean()),
                     residual_p95=float(np.percentile(pf, 95)), residual_max=float(pf.max()),
                     per_frame=per_frame, fitted_world=fitted)
