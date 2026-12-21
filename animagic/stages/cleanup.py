"""Mocap-style clean-up of a solved motion: root motion from the stance feet, and foot locking.

A generated clip with a locked camera keeps the character centred, so a walking animal walks on a treadmill: the
body never moves and the planted feet slide backward. Reproducing that faithfully looks like moonwalking. Every
mocap pipeline fixes this after the solve, and so does this stage:

1. stance detection per foot group (lowest points of each foot, from the solved motion),
2. belt velocity = how fast the planted feet move (horizontal), smoothed and integrated into a root offset,
3. foot lock: a short warm-started re-solve where each planted foot's centroid must follow the belt exactly
   (no jitter, no drift relative to it), then the root offset is added so planted feet stand still in the world.
"""
from __future__ import annotations

import numpy as np

from ..rig import RigData
from .fit import lbs
from .ik import IKResult, foot_groups, params_from_result, solve_ik_views


def _gauss_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(x) < 3:
        return x
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r),) + ((0, 0),) * (x.ndim - 1), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], 1) if x.ndim == 2 \
        else np.convolve(pad, k, mode="valid")


def motion_vertices(rig: RigData, R_world: np.ndarray, t_all: np.ndarray) -> np.ndarray:
    """(T,V,3) world-space vertices of a solved motion."""
    return np.stack([rig.arm_to_world(lbs(rig.verts_arm, rig.weights, rig.heads, R_world[t], t_all[t])) for t in range(R_world.shape[0])])


def foot_tracks_from_verts(verts: np.ndarray, groups: list[dict]) -> list[dict]:
    """Per foot group: centroid (T,3) and lowest z (T,) of its vertices, from (T,V,3) world vertices."""
    return [{"bone": g["bone"], "vert_idx": g["vert_idx"], "centroid": verts[:, g["vert_idx"]].mean(1),
             "lowest": verts[:, g["vert_idx"], 2].min(1)} for g in groups]


def foot_tracks(rig: RigData, R_world: np.ndarray, t_all: np.ndarray, groups: list[dict]) -> list[dict]:
    """Per foot group: centroid (T,3) and lowest z (T,) of its vertices in world space."""
    return foot_tracks_from_verts(motion_vertices(rig, R_world, t_all), groups)


def stance_frames(lowest: np.ndarray, char_height: float, band: float = 0.04, min_run: int = 3,
                  fwd_vel: np.ndarray | None = None, diag: float = 1.0, fwd_tol: float = 0.001) -> np.ndarray:
    """Boolean (T,): the foot is planted = its lowest point is within `band` x character height of the lowest
    level it reaches, for at least min_run consecutive frames. With ``fwd_vel`` (T,) (velocity along the facing
    direction) a planted foot must also not be moving forward: on a treadmill the planted feet go backward and
    the swinging ones forward at the same height, and only the former measure the belt."""
    floor = np.percentile(lowest, 5)
    on = lowest <= floor + band * char_height
    if fwd_vel is not None:
        on = on & (fwd_vel <= fwd_tol * diag)
    out = np.zeros_like(on)
    t = 0
    while t < len(on):
        if on[t]:
            u = t
            while u < len(on) and on[u]:
                u += 1
            if u - t >= min_run:
                out[t:u] = True
            t = u
        else:
            t += 1
    return out


def belt_velocity(feet: list[dict], stance: list[np.ndarray], diag: float, sigma: float = 2.0,
                  min_speed: float = 0.001) -> np.ndarray:
    """Horizontal velocity (T,2) of the ground under the character: minus the mean velocity of the planted feet.
    Frames with no planted foot are interpolated; speeds below min_speed x diag per frame are treated as zero
    (a standing character with jittering feet must not drift)."""
    T = len(stance[0])
    v = np.full((T, 2), np.nan)
    for t in range(T - 1):
        vs = [-(f["centroid"][t + 1, :2] - f["centroid"][t, :2]) for f, st in zip(feet, stance) if st[t] and st[t + 1]]
        if vs:
            v[t] = np.median(vs, axis=0)
    ok = np.isfinite(v[:, 0])
    if not ok.any():
        return np.zeros((T, 2))
    for k in range(2):
        v[:, k] = np.interp(np.arange(T), np.where(ok)[0], v[ok, k])
    v = _gauss_smooth(v, sigma)
    speed = np.linalg.norm(v, axis=1)
    v[speed < min_speed * diag] = 0.0
    v[-1] = 0.0
    return v


def facing_direction(feet: list[dict], front: np.ndarray | None) -> np.ndarray:
    """Unit horizontal facing direction: the given front vector, else the principal axis of the feet's motion,
    signed so that the feet mostly move backward along it (stance lasts longer than swing)."""
    if front is not None and np.linalg.norm(np.asarray(front, dtype=np.float64)[:2]) > 1e-6:
        f = np.asarray(front, dtype=np.float64)[:2]
        return f / np.linalg.norm(f)
    vel = np.concatenate([f["centroid"][1:, :2] - f["centroid"][:-1, :2] for f in feet])
    u, _, vt = np.linalg.svd(vel - vel.mean(0), full_matrices=False)
    axis = vt[0]
    proj = vel @ axis
    return axis if (proj < 0).mean() >= 0.5 else -axis


def cleanup_motion(rig: RigData, res: IKResult, *, views: list[dict], T: int, fps: float, out_bvh, mode: str = "lock",
                   front: np.ndarray | None = None, w_anchor: float = 200.0, iters: int | None = None,
                   solve_kwargs: dict | None = None, log=None) -> dict:
    """Returns {"R_world", "t_all" (offset applied), "offset" (T,3), "stats"}. mode: "root" (root motion only) or
    "lock" (root motion + foot lock re-solve), or "contact" (constrained legs and grounded body height).
    Contact mode preserves incoming body rotation and horizontal motion, so it does not reapply the
    whole-body objective in solve_kwargs. ``front`` is world-space facing."""
    if mode == 'contact':
        from .contact_cleanup import cleanup_contacts
        return cleanup_contacts(rig, res, views=views, T=T, fps=fps, out_bvh=out_bvh,
                                front=front, iters=160 if iters is None else iters, log=log)
    if mode not in ('root', 'lock'):
        raise ValueError(f'Unknown cleanup mode: {mode}')
    iters = 120 if iters is None else iters
    groups = foot_groups(rig)
    stats: dict = {"feet": len(groups), "mode": mode}
    R, t_all = res.R_world, res.t_root
    if not groups:
        return {"R_world": R, "t_all": t_all, "offset": np.zeros((T, 3)), "stats": {**stats, "skipped": "no foot groups"}}
    char_h = float(rig.verts_world[:, 2].max() - rig.verts_world[:, 2].min()) or 1.0
    feet = foot_tracks(rig, R, t_all, groups)
    fwd = facing_direction(feet, front)
    stance = []
    for f in feet:
        fv = np.zeros(T)
        fv[:-1] = (f["centroid"][1:, :2] - f["centroid"][:-1, :2]) @ fwd
        fv[-1] = fv[-2] if T > 1 else 0.0
        stance.append(stance_frames(f["lowest"], char_h, fwd_vel=fv, diag=rig.diag))
    v = belt_velocity(feet, stance, rig.diag)
    offset = np.zeros((T, 3))
    offset[1:, :2] = np.cumsum(v[:-1], axis=0)
    speed = np.linalg.norm(v, axis=1)
    stats.update({"stance_fraction": float(np.mean([s.mean() for s in stance])),
                  "belt_speed_diag_per_s": float(speed.mean() / rig.diag * fps),
                  "travel_diag": float(np.linalg.norm(offset[-1, :2]) / rig.diag)})

    def slide(feet_, stance_, off):
        vals = []
        for f, st in zip(feet_, stance_):
            p = f["centroid"][:, :2] + off[:, :2]
            step = np.linalg.norm(p[1:] - p[:-1], axis=1)
            m = st[1:] & st[:-1]
            if m.any():
                vals.append(step[m].mean())
        return float(np.mean(vals) / rig.diag * 100) if vals else float("nan")

    stats["slide_before_pct_diag_per_frame"] = slide(feet, stance, np.zeros((T, 3)))
    stats["slide_after_root_motion"] = slide(feet, stance, offset)
    if mode == "lock":
        anchors = []
        for f, st in zip(feet, stance):
            t = 0
            while t < T:
                if st[t]:
                    u = t
                    while u < T and st[u]:
                        u += 1
                    frames = np.arange(t, u)
                    # in the camera frame the planted foot must move exactly with the belt: world position constant
                    base = f["centroid"][t] + offset[t]
                    targets = base[None] - offset[frames]
                    targets[:, 2] = f["centroid"][frames, 2].mean()
                    anchors.append({"vert_idx": f["vert_idx"], "frames": frames, "targets": targets})
                    t = u
                else:
                    t += 1
        if anchors:
            kw = dict(solve_kwargs or {})
            kw.pop("log", None)
            init = params_from_result(rig, R, t_all)
            res2 = solve_ik_views(rig, views, T, fps, out_bvh, iters=iters, anchors=anchors, w_anchor=w_anchor, init=init,
                                  log=log, **kw)
            R, t_all = res2.R_world, res2.t_root
            feet2 = foot_tracks(rig, R, t_all, groups)
            stats["slide_after_lock"] = slide(feet2, stance, offset)
            stats["lock_reproj_px_median"] = res2.reproj_px_median
            stats["anchored_segments"] = len(anchors)
    t_out = t_all + offset[:, None, :]
    return {"R_world": R, "t_all": t_out, "offset": offset, "stats": stats}


def gait_phase(rig: RigData, verts: np.ndarray, front: np.ndarray, frames: slice | None = None) -> dict:
    """Left/right phase of mirrored foot groups from (T,V,3) world vertices: correlation of their forward positions
    (a trot or walk alternates, correlation near -1; a hop moves them together, near +1)."""
    from ..rig import mirror_pairs
    groups = foot_groups(rig)
    if len(groups) < 2:
        return {}
    feet = foot_tracks_from_verts(verts, groups)
    pairs = mirror_pairs(rig.bone_names, rig.heads)
    by_bone = {f["bone"]: f for f in feet}
    fwd = np.asarray(front, dtype=np.float64)[:2]
    fwd = fwd / (np.linalg.norm(fwd) or 1.0)
    sl = frames if frames is not None else slice(None)
    body = verts[sl].mean(1)[:, :2] @ fwd   # positions relative to the body, so root motion does not count as phase
    out = {}
    for b, f in by_bone.items():
        m = pairs.get(b)
        if m is None or m not in by_bone or rig.bone_names[b] > rig.bone_names[m]:
            continue
        a = (f["centroid"][sl, :2] @ fwd) - body
        c = (by_bone[m]["centroid"][sl, :2] @ fwd) - body
        a, c = a - a.mean(), c - c.mean()
        den = np.sqrt((a * a).sum() * (c * c).sum())
        out[f"{rig.bone_names[b]}|{rig.bone_names[m]}"] = float((a * c).sum() / den) if den > 0 else float("nan")
    return out
