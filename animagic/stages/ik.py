"""Skeletal motion from 2D point tracks by reprojection IK.

The video's first frame is our own render, so every tracked point is a known mesh vertex and the camera is
known exactly. We solve, jointly over all frames, per-bone local rotations (axis-angle, relative to the parent)
and a root translation so that the skinned mesh, projected through that camera, follows the tracks.
Losses: Huber reprojection weighted by track visibility, temporal smoothness, and a weak rest-pose prior.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import bvh as bvhlib
from ..camera import PinholeCamera
from ..rig import RigData
from .fit import build_bvh


def axis_angle_to_matrix(v: torch.Tensor) -> torch.Tensor:
    theta = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = v / theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zero = torch.zeros_like(kx)
    K = torch.stack([torch.stack([zero, -kz, ky], -1), torch.stack([kz, zero, -kx], -1), torch.stack([-ky, kx, zero], -1)], -2)
    I = torch.eye(3, dtype=v.dtype, device=v.device).expand(K.shape)
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    return I + s * K + (1 - c) * (K @ K)


@dataclass
class IKResult:
    bvh_path: Path
    R_world: np.ndarray        # (T,B,3,3) world-space delta rotation per bone
    t_root: np.ndarray         # (T,B,3) pivot translation per bone (pivot = head + t)
    reproj_px_median: float
    reproj_px_mean: float
    char_height_px: float
    reproj_norm: float         # median pixel error / character pixel height at frame 0
    per_frame_px: list[float]
    n_tracks: int
    iters: int


class IKModel(torch.nn.Module):
    def __init__(self, rig: RigData, cam: PinholeCamera, vert_idx: np.ndarray, k: int = 4):
        super().__init__()
        f64 = torch.float64
        rest = torch.tensor(rig.verts_arm[vert_idx], dtype=f64)                       # (N,3)
        W = rig.weights[vert_idx]                                                      # (N,B)
        top = np.argsort(-W, axis=1)[:, :k]
        wk = np.take_along_axis(W, top, axis=1)
        wk = wk / np.maximum(wk.sum(1, keepdims=True), 1e-9)
        self.register_buffer("rest", rest)
        self.register_buffer("bidx", torch.tensor(top, dtype=torch.long))              # (N,k)
        self.register_buffer("wk", torch.tensor(wk, dtype=f64))                        # (N,k)
        self.register_buffer("heads", torch.tensor(rig.heads, dtype=f64))              # (B,3)
        self.parents = [int(p) for p in rig.parents]
        A = torch.tensor(rig.arm_world, dtype=f64)
        self.register_buffer("A_rot", A[:3, :3])
        self.register_buffer("A_t", A[:3, 3])
        self.register_buffer("R_wc", torch.tensor(cam.R_wc, dtype=f64))
        self.register_buffer("t_wc", torch.tensor(cam.t_wc, dtype=f64))
        self.f, self.cx, self.cy = cam.f_px, cam.cx, cam.cy
        self.B = rig.n_bones
        # unit bone directions (armature space) for the twist prior, camera forward axis (world) for the depth prior
        d = rig.tails - rig.heads
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        self.register_buffer("bone_dir", torch.tensor(d, dtype=f64))                  # (B,3)
        self.register_buffer("view_axis", torch.tensor(cam.R_wc[2], dtype=f64))        # world direction of camera +Z
        self.floor_z = float(rig.verts_world[:, 2].min())

    def fk(self, local_aa: torch.Tensor, root_t: torch.Tensor):
        """local_aa (T,B,3), root_t (T,3) -> world delta rotations D (T,B,3,3), pivot positions P (T,B,3)."""
        L = axis_angle_to_matrix(local_aa)
        D: list[torch.Tensor] = [None] * self.B  # type: ignore[list-item]
        P: list[torch.Tensor] = [None] * self.B  # type: ignore[list-item]
        for b in range(self.B):
            p = self.parents[b]
            if p < 0:
                D[b] = L[:, b]
                P[b] = self.heads[b] + root_t
            else:
                D[b] = D[p] @ L[:, b]
                P[b] = (D[p] @ (self.heads[b] - self.heads[p])) + P[p]
        return torch.stack(D, 1), torch.stack(P, 1)

    def forward(self, local_aa: torch.Tensor, root_t: torch.Tensor):
        D, P = self.fk(local_aa, root_t)
        Dk = D[:, self.bidx]                                     # (T,N,k,3,3)
        Pk = P[:, self.bidx]                                     # (T,N,k,3)
        rel = self.rest[:, None, :] - self.heads[self.bidx]      # (N,k,3)
        moved = torch.einsum("tnkij,nkj->tnki", Dk, rel) + Pk    # (T,N,k,3)
        v_arm = (self.wk[None, :, :, None] * moved).sum(2)       # (T,N,3)
        v_world = v_arm @ self.A_rot.T + self.A_t
        c = v_world @ self.R_wc.T + self.t_wc
        z = (-c[..., 2]).clamp_min(1e-6)
        u = self.cx + self.f * c[..., 0] / z
        w = self.cy - self.f * c[..., 1] / z
        return torch.stack([u, w], -1), v_world, D, P


def solve_ik(rig: RigData, cam: PinholeCamera, vert_idx: np.ndarray, tracks: np.ndarray, visibility: np.ndarray,
             fps: float, out_bvh: Path, *, iters: int = 400, lr: float = 0.02, huber_px: float = 4.0,
             w_smooth: float = 2.0, w_prior: float = 0.02, w_root: float = 0.5, vis_min: float = 0.5,
             w_twist: float = 0.0, w_floor: float = 0.0, w_depth: float = 0.0, smooth_order: int = 2,
             vis_floor: float = 0.3, observation_mask: np.ndarray | None = None, log=None) -> IKResult:
    T, N = tracks.shape[:2]
    model = IKModel(rig, cam, vert_idx)
    tr = torch.tensor(tracks, dtype=torch.float64)
    # visibility as a soft weight: confident points count fully, occluded ones at vis_floor (the tracker keeps
    # estimating positions through brief occlusions, which is better than nothing for fast limbs)
    mask = np.ones_like(visibility, dtype=bool) if observation_mask is None else np.asarray(observation_mask, dtype=bool)
    if mask.shape != np.asarray(visibility).shape:
        raise ValueError("observation_mask must have shape (frames, points)")
    vis = torch.tensor(np.where(visibility >= vis_min, 1.0, vis_floor).astype(np.float64) * mask, dtype=torch.float64)
    local_aa = torch.zeros((T, model.B, 3), dtype=torch.float64, requires_grad=True)
    root_t = torch.zeros((T, 3), dtype=torch.float64, requires_grad=True)
    # normalise pixel errors by the character's size on screen at frame 0
    with torch.no_grad():
        px0, _, _, _ = model(local_aa, root_t)
    char_h = float(px0[0, :, 1].max() - px0[0, :, 1].min()) or 1.0
    opt = torch.optim.Adam([local_aa, root_t], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr * 0.05)
    huber = torch.nn.HuberLoss(reduction="none", delta=huber_px)
    for it in range(iters):
        opt.zero_grad()
        px, v_world, _, _ = model(local_aa, root_t)
        err = huber(px, tr).sum(-1)                                          # (T,N)
        l_rep = (err * vis).sum() / vis.sum().clamp_min(1.0) / char_h
        if smooth_order == 2:  # penalise acceleration: periodic motion passes, jitter does not
            l_smooth = ((local_aa[2:] - 2 * local_aa[1:-1] + local_aa[:-2]) ** 2).sum(-1).mean() \
                + w_root * ((root_t[2:] - 2 * root_t[1:-1] + root_t[:-2]) ** 2).sum(-1).mean()
        else:
            l_smooth = ((local_aa[1:] - local_aa[:-1]) ** 2).sum(-1).mean() + w_root * ((root_t[1:] - root_t[:-1]) ** 2).sum(-1).mean()
        l_prior = (local_aa ** 2).sum(-1).mean() + w_root * (root_t ** 2).sum(-1).mean()
        loss = l_rep + w_smooth * l_smooth + w_prior * l_prior
        if w_twist:  # rotation about a bone's own axis is invisible for thin parts: keep it small
            twist = (local_aa * model.bone_dir[None]).sum(-1)
            loss = loss + w_twist * (twist ** 2).mean()
        if w_floor:  # nothing goes below the character's rest-pose floor
            pen = torch.relu(model.floor_z - v_world[..., 2])
            loss = loss + w_floor * (pen ** 2).mean() / (rig.diag ** 2)
        if w_depth:  # locked camera, subject stays in frame: root motion along the view axis is small
            loss = loss + w_depth * ((root_t @ model.view_axis) ** 2).mean() / (rig.diag ** 2)
        loss.backward()
        opt.step()
        sched.step()
        if log and (it % 100 == 0 or it == iters - 1):
            log(f"ik iter {it}: reproj {float(l_rep.detach()) * char_h:.2f}px  smooth {float(l_smooth.detach()):.4f}  prior {float(l_prior.detach()):.4f}")
    with torch.no_grad():
        px, _, D, P = model(local_aa, root_t)
        e = (px - tr).norm(dim=-1)
        m = vis > 0
        per_frame = [float(e[t][m[t]].median()) if m[t].any() else float("nan") for t in range(T)]
        med = float(e[m].median())
        mean = float(e[m].mean())
        R_world = D.numpy()
        t_all = (P - model.heads[None]).numpy()
    bvh = build_bvh(rig, R_world, t_all, fps)
    out_bvh.parent.mkdir(parents=True, exist_ok=True)
    bvhlib.write(bvh, out_bvh)
    return IKResult(bvh_path=out_bvh, R_world=R_world, t_root=t_all, reproj_px_median=med, reproj_px_mean=mean,
                    char_height_px=char_h, reproj_norm=med / char_h, per_frame_px=per_frame, n_tracks=N, iters=iters)


def safe_points(pixels: np.ndarray, visible: np.ndarray, part_of_vertex: np.ndarray, parents: np.ndarray,
                margin_px: float = 4.0, min_neighbours: int = 1) -> np.ndarray:
    """Visible vertices that are safe to track: not within margin_px of a visible vertex of a non-adjacent bone (the
    other leg's silhouette, where a tracker patch straddles both limbs) and not an isolated sliver (fewer than
    min_neighbours visible vertices of the same bone within 2 x margin). Returns vertex indices."""
    from scipy.spatial import cKDTree
    vis = np.where(np.asarray(visible))[0]
    if len(vis) == 0:
        return vis
    P = np.asarray(pixels)[vis]
    parts = np.asarray(part_of_vertex)[vis]
    tree = cKDTree(P)
    bad = np.zeros(len(vis), bool)
    pairs = tree.query_pairs(margin_px, output_type="ndarray")
    if len(pairs):
        a, b = parts[pairs[:, 0]], parts[pairs[:, 1]]
        adjacent = (a == b) | (parents[a] == b) | (parents[b] == a)
        bad[pairs[~adjacent, 0]] = True
        bad[pairs[~adjacent, 1]] = True
    neigh = tree.query_ball_point(P, 2.0 * margin_px)
    for k, nb in enumerate(neigh):
        if sum(1 for j in nb if parts[j] == parts[k]) - 1 < min_neighbours:
            bad[k] = True
    return vis[~bad]


def select_queries(projection: dict, max_points: int = 2500, seed: int = 0, part_of_vertex: np.ndarray | None = None,
                   parents: np.ndarray | None = None, margin_px: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Pick tracked vertices: visible ones, spread evenly; with part info and a margin, only points clear of other
    limbs' silhouettes (see safe_points). Returns (vertex indices, pixel coords (N,2))."""
    if part_of_vertex is not None and parents is not None and margin_px > 0:
        vis = safe_points(projection["pixels"], projection["visible"], part_of_vertex, parents, margin_px)
    else:
        vis = np.where(projection["visible"])[0]
    if len(vis) > max_points:
        rng = np.random.default_rng(seed)
        vis = np.sort(rng.choice(vis, max_points, replace=False))
    return vis, projection["pixels"][vis].astype(np.float32)


def reject_duplicate_tracks(tracks: np.ndarray, visibility: np.ndarray, vert_idx: np.ndarray, part_of_vertex: np.ndarray,
                            parents: np.ndarray, depth0: np.ndarray, char_height_px: float, tol: float = 0.01,
                            min_frames: int = 6, vis_min: float = 0.5) -> tuple[np.ndarray, int]:
    """Two tracks of non-adjacent bones that share a trajectory are one limb's pixels seen twice (the hidden leg's
    tracks captured by the near leg). The farther one (rest-pose camera depth) is marked invisible on the frames
    where they coincide. Returns (visibility, n_track_frames_dropped)."""
    from scipy.spatial import cKDTree
    T = tracks.shape[0]
    r = tol * char_height_px
    part = np.asarray(part_of_vertex)[vert_idx]
    depth = np.asarray(depth0)[vert_idx]
    hits: dict[tuple[int, int], list[int]] = {}
    for t in range(T):
        idx = np.where(visibility[t] >= vis_min)[0]
        if len(idx) < 2:
            continue
        pairs = cKDTree(tracks[t][idx]).query_pairs(r, output_type="ndarray")
        if len(pairs) == 0:
            continue
        a, b = idx[pairs[:, 0]], idx[pairs[:, 1]]
        pa, pb = part[a], part[b]
        keep = (pa != pb) & (parents[pa] != pb) & (parents[pb] != pa)
        for i, j in zip(a[keep], b[keep]):
            hits.setdefault((int(i), int(j)), []).append(t)
    vis = visibility.copy()
    n = 0
    for (i, j), frames in hits.items():
        if len(frames) < min_frames:
            continue
        far = i if depth[i] > depth[j] else j
        fr = np.array(frames)
        n += int((vis[fr, far] >= vis_min).sum())
        vis[fr, far] = 0.0
    return vis, n


def params_from_result(rig: RigData, R_world: np.ndarray, t_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solver parameters (local axis-angle per bone, root translation) that reproduce a solved motion: warm start."""
    from scipy.spatial.transform import Rotation
    T, B = R_world.shape[:2]
    local = np.zeros((T, B, 3))
    for b in range(B):
        p = int(rig.parents[b])
        M = R_world[:, b] if p < 0 else np.einsum("tji,tjk->tik", R_world[:, p], R_world[:, b])
        local[:, b] = Rotation.from_matrix(M).as_rotvec()
    root = int(np.where(rig.parents < 0)[0][0])
    return local, t_all[:, root].copy()


def solve_ik_multi(rig: RigData, views: list[dict], fps: float, out_bvh: Path, *, iters: int = 300, lr: float = 0.02,
                   huber_px: float = 4.0, w_smooth: float = 2.0, w_prior: float = 0.02, w_root: float = 0.5,
                   vis_min: float = 0.5, w_twist: float = 1.0, w_floor: float = 50.0, w_depth: float = 5.0,
                   smooth_order: int = 2, vis_floor: float = 0.3,
                   hinge_axes: np.ndarray | None = None, w_hinge: float = 0.0, log=None) -> IKResult:
    """Like solve_ik but with several synchronized views: views = [{"cam", "vert_idx", "tracks", "visibility"}, ...].
    All views must have the same frame count; one set of bone rotations explains all of them."""
    T = views[0]["tracks"].shape[0]
    models = [IKModel(rig, v["cam"], v["vert_idx"]) for v in views]
    trs = [torch.tensor(v["tracks"], dtype=torch.float64) for v in views]
    viss = [torch.tensor(np.where(v["visibility"] >= vis_min, 1.0, vis_floor).astype(np.float64)) for v in views]
    B = rig.n_bones
    local_aa = torch.zeros((T, B, 3), dtype=torch.float64, requires_grad=True)
    root_t = torch.zeros((T, 3), dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        chars = [float(m(local_aa, root_t)[0][0, :, 1].max() - m(local_aa, root_t)[0][0, :, 1].min()) or 1.0 for m in models]
    opt = torch.optim.Adam([local_aa, root_t], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr * 0.05)
    huber = torch.nn.HuberLoss(reduction="none", delta=huber_px)
    for it in range(iters):
        opt.zero_grad()
        l_rep = 0.0
        v_world = None
        for m, tr, vis, ch in zip(models, trs, viss, chars):
            px, vw, _, _ = m(local_aa, root_t)
            v_world = vw if v_world is None else v_world
            l_rep = l_rep + (huber(px, tr).sum(-1) * vis).sum() / vis.sum().clamp_min(1.0) / ch
        l_rep = l_rep / len(models)
        if smooth_order == 2:
            l_smooth = ((local_aa[2:] - 2 * local_aa[1:-1] + local_aa[:-2]) ** 2).sum(-1).mean() \
                + w_root * ((root_t[2:] - 2 * root_t[1:-1] + root_t[:-2]) ** 2).sum(-1).mean()
        else:
            l_smooth = ((local_aa[1:] - local_aa[:-1]) ** 2).sum(-1).mean() + w_root * ((root_t[1:] - root_t[:-1]) ** 2).sum(-1).mean()
        l_prior = (local_aa ** 2).sum(-1).mean() + w_root * (root_t ** 2).sum(-1).mean()
        loss = l_rep + w_smooth * l_smooth + w_prior * l_prior
        m0 = models[0]
        if w_twist:
            loss = loss + w_twist * (((local_aa * m0.bone_dir[None]).sum(-1)) ** 2).mean()
        if hinge_axes is not None and w_hinge > 0:  # local rotation should stay about each bone's dominant axis
            ax = torch.as_tensor(hinge_axes, dtype=local_aa.dtype, device=local_aa.device)  # zero rows = unconstrained
            off = local_aa - (local_aa * ax[None]).sum(-1, keepdim=True) * ax[None]
            constrained = ax.square().sum(-1) > 0
            loss = loss + w_hinge * ((off ** 2).sum(-1) * constrained[None]).mean()
        if w_floor:
            loss = loss + w_floor * (torch.relu(m0.floor_z - v_world[..., 2]) ** 2).mean() / (rig.diag ** 2)
        if w_depth:
            loss = loss + w_depth * ((root_t @ m0.view_axis) ** 2).mean() / (rig.diag ** 2)
        loss.backward()
        opt.step()
        sched.step()
        if log and (it % 100 == 0 or it == iters - 1):
            log(f"ik iter {it}: reproj {float(l_rep.detach()) * chars[0]:.2f}px")
    with torch.no_grad():
        px, _, D, P = models[0](local_aa, root_t)
        e = (px - trs[0]).norm(dim=-1)
        mm = viss[0] > 0.99
        per_frame = [float(e[t][mm[t]].median()) if mm[t].any() else float("nan") for t in range(T)]
        med = float(e[mm].median())
        R_world = D.numpy()
        t_all = (P - models[0].heads[None]).numpy()
    bvh = build_bvh(rig, R_world, t_all, fps)
    out_bvh.parent.mkdir(parents=True, exist_ok=True)
    bvhlib.write(bvh, out_bvh)
    return IKResult(bvh_path=out_bvh, R_world=R_world, t_root=t_all, reproj_px_median=med, reproj_px_mean=float(e[mm].mean()),
                    char_height_px=chars[0], reproj_norm=med / chars[0], per_frame_px=per_frame,
                    n_tracks=sum(len(v["vert_idx"]) for v in views), iters=iters)


def solve_ik_views(rig: RigData, views: list[dict], T: int, fps: float, out_bvh: Path, *, iters: int = 400, lr: float = 0.02,
                   prior3d: np.ndarray | None = None, w_prior3d: float = 0.0, prior3d_depth_only: bool = True,
                   contacts: list[dict] | None = None, w_contact: float = 0.0,
                   hinge_axes: np.ndarray | None = None, w_hinge: float = 0.0,
                   silhouette: dict | None = None, w_sil: float = 0.0, sil_batch: int = 16, sil_sigma: float = 1e-2,
                   sil_mode: str = "both",
                   anchors: list[dict] | None = None, w_anchor: float = 0.0, init: tuple | None = None,
                   device: str = "cpu", dtype=torch.float64,
                   huber_px: float = 4.0, w_smooth: float = 2.0, w_prior: float = 0.02, w_root: float = 0.5,
                   vis_min: float = 0.5, w_twist: float = 1.0, w_floor: float = 50.0, w_depth: float = 5.0,
                   smooth_order: int = 2, vis_floor: float = 0.3, w_cam_smooth: float = 50.0,
                   cam_free: tuple[str, ...] = ("yaw", "k", "dist"), cam_drift: bool = False, motion_profile: dict | None = None, pose_reference: dict | None = None, log=None) -> IKResult:
    """Multi-view IK where each view may cover a subset of the global frames and may have an approximately known,
    possibly moving camera that is refined jointly with the pose.

    views[i] = {"cams": list[PinholeCamera] (one per view frame) or a single PinholeCamera, "vert_idx", "tracks" (Tv,N,2),
                "visibility" (Tv,N), "frame_map" (Tv,) global frame indices, "learn_camera": bool}
    Optional ``observation_mask`` (Tv,N) excludes known bad matches even when vis_floor is nonzero.
    """
    from ..character_profile import MotionPrior
    profile_prior = MotionPrior(rig, motion_profile) if motion_profile else None
    f64 = dtype
    dev = torch.device(device)
    prepared = []
    for v in views:
        cams = v["cams"] if isinstance(v["cams"], list) else [v["cams"]] * v["tracks"].shape[0]
        Tv = v["tracks"].shape[0]
        R0 = torch.tensor(np.stack([c.R_wc for c in cams]), dtype=f64, device=dev)
        t0 = torch.tensor(np.stack([c.t_wc for c in cams]), dtype=f64, device=dev)
        fm = torch.tensor(np.asarray(v.get("frame_map", np.arange(Tv))), dtype=torch.long, device=dev)
        model = IKModel(rig, cams[0], v["vert_idx"]).to(device=dev, dtype=f64)
        observation_mask = np.asarray(v.get("observation_mask", np.ones(v["tracks"].shape[:2], dtype=bool)), dtype=bool)
        if observation_mask.shape != v["tracks"].shape[:2]:
            raise ValueError("observation_mask must have shape (frames, points)")
        prepared.append(dict(model=model, R0=R0, t0=t0, fm=fm, f=cams[0].f_px, cx=cams[0].cx, cy=cams[0].cy,
                             tr=torch.tensor(v["tracks"], dtype=f64, device=dev),
                             vis=torch.tensor(np.where(v["visibility"] >= vis_min, 1.0, vis_floor).astype(np.float64)
                                              * np.asarray(v.get("point_weights", np.ones(v["tracks"].shape[1])))[None, :]
                                              * observation_mask, dtype=f64, device=dev),
                             learn=bool(v.get("learn_camera", False)), weight=float(v.get("weight", 1.0)),
                             # camera correction = orbit terms shared by the whole view (yaw offset, arc-angle scale,
                             # elevation, log-distance) about the subject centre + small smoothed per-frame drift
                             orbit=torch.zeros(4, dtype=f64, device=dev, requires_grad=bool(v.get("learn_camera", False))),
                             orbit_angles=torch.tensor(np.asarray(v.get("orbit_angles", np.zeros(Tv))), dtype=f64, device=dev),
                             center=torch.tensor(np.asarray(v.get("center", rig.verts_world.mean(0))), dtype=f64, device=dev),
                             cam_aa=torch.zeros((Tv, 3), dtype=f64, device=dev, requires_grad=bool(v.get("learn_camera", False))),
                             cam_t=torch.zeros((Tv, 3), dtype=f64, device=dev, requires_grad=bool(v.get("learn_camera", False)))))
    B = rig.n_bones
    reference = None
    if pose_reference is not None:
        local_ref = np.asarray(pose_reference['local'])
        weights_ref = np.asarray(pose_reference['weights'])
        if local_ref.shape != (T,B,3) or weights_ref.shape != (T,B) or not np.isfinite(local_ref).all() or not np.isfinite(weights_ref).all() or np.any(weights_ref < 0):
            raise ValueError('Invalid action pose reference')
        reference = (axis_angle_to_matrix(torch.tensor(local_ref,dtype=f64,device=dev)),
                     torch.tensor(weights_ref,dtype=f64,device=dev))
    if init is not None:  # warm start from a previous solve (see params_from_result)
        local_aa = torch.tensor(np.asarray(init[0]), dtype=f64, device=dev).requires_grad_(True)
        root_t = torch.tensor(np.asarray(init[1]), dtype=f64, device=dev).requires_grad_(True)
    else:
        local_aa = torch.zeros((T, B, 3), dtype=f64, device=dev, requires_grad=True)
        root_t = torch.zeros((T, 3), dtype=f64, device=dev, requires_grad=True)
    # optional anchors: the centroid of a vertex group must sit at given world positions on given frames (foot locks)
    anchor_models = []
    if anchors and w_anchor > 0:
        cam0 = views[0]["cams"] if not isinstance(views[0]["cams"], list) else views[0]["cams"][0]
        for an in anchors:
            am = IKModel(rig, cam0, np.asarray(an["vert_idx"])).to(device=dev, dtype=f64)
            anchor_models.append((am, torch.tensor(np.asarray(an["frames"]), dtype=torch.long, device=dev),
                                  torch.tensor(np.asarray(an["targets"], dtype=np.float64), dtype=f64, device=dev)))
    # optional silhouette term (needs pytorch3d; meant for the GPU): render the full posed mesh as a soft mask and
    # match the video's character mask on a random batch of frames each iteration
    sil = None
    if silhouette is not None and w_sil > 0:
        from pytorch3d.renderer import (BlendParams, MeshRasterizer, MeshRenderer, PerspectiveCameras, RasterizationSettings,
                                        SoftSilhouetteShader)
        from pytorch3d.structures import Meshes
        masks = torch.tensor(np.asarray(silhouette["masks"], dtype=np.float32), dtype=f64, device=dev)   # (Tm,h,w)
        h, w = masks.shape[1:]
        scam = silhouette["cam"]                                                                            # PinholeCamera at mask res
        Dg = np.diag([-1.0, 1.0, -1.0])
        Rp = torch.tensor((scam.R_wc.T @ Dg)[None], dtype=torch.float32, device=dev)
        Tp = torch.tensor((Dg @ scam.t_wc)[None], dtype=torch.float32, device=dev)
        p3d_cam = PerspectiveCameras(R=Rp, T=Tp, focal_length=torch.tensor([[scam.f_px, scam.f_px]], device=dev),
                                     principal_point=torch.tensor([[scam.cx, scam.cy]], device=dev), in_ndc=False,
                                     image_size=torch.tensor([[h, w]], device=dev), device=dev)
        # wide blur so the silhouette gradient reaches limbs that are tens of pixels off (sigma in NDC units)
        blend = BlendParams(sigma=sil_sigma, gamma=1e-4)
        raster = RasterizationSettings(image_size=(h, w), blur_radius=float(np.log(1.0 / 1e-4 - 1.0) * blend.sigma), faces_per_pixel=50)
        renderer = MeshRenderer(rasterizer=MeshRasterizer(cameras=p3d_cam, raster_settings=raster), shader=SoftSilhouetteShader(blend_params=blend))
        # distance transform of the mask's complement: how far each pixel is from the character in the video
        from scipy import ndimage
        dt = np.stack([ndimage.distance_transform_edt(1.0 - (np.asarray(silhouette["masks"][k], np.float32) > 0.5)) for k in range(len(silhouette["masks"]))])
        dt_t = torch.tensor(dt / max(h, 1), dtype=f64, device=dev)   # in units of image height
        full = IKModel(rig, views[0]["cams"] if not isinstance(views[0]["cams"], list) else views[0]["cams"][0], np.arange(rig.verts_arm.shape[0])).to(device=dev, dtype=f64)
        faces = torch.tensor(np.asarray(rig.faces), dtype=torch.long, device=dev)
        sil_frames = torch.tensor(np.asarray(silhouette.get("frame_map", np.arange(masks.shape[0]))), dtype=torch.long, device=dev)
        sil = dict(masks=masks, renderer=renderer, full=full, faces=faces, frames=sil_frames, dt=dt_t)
    # optional weak 3D prior: a (T, V, 3) world-space vertex sequence (e.g. an R-DMesh reconstruction) that the
    # solved mesh is pulled toward; supplies depth that a single view cannot, without dictating timing/amplitude
    p3d = None
    if prior3d is not None and w_prior3d > 0:  # per view: the prior on that view's frames and vertices
        pr = np.asarray(prior3d)
        p3d = [torch.tensor(pr[np.asarray(v.get("frame_map", np.arange(v["tracks"].shape[0])))][:, v["vert_idx"]], dtype=f64, device=dev)
               for v in views if not v.get("learn_camera", False)]
    # foot contacts: auxiliary LBS evaluation of the contact vertices (they need not be tracked)
    contact_models = []
    if contacts and w_contact > 0:
        for cg in contacts:
            cm = IKModel(rig, views[0]["cams"] if not isinstance(views[0]["cams"], list) else views[0]["cams"][0], np.asarray(cg["vert_idx"]))
            contact_models.append((cm.to(device=dev, dtype=f64), torch.tensor(np.asarray(cg["frames"]), dtype=torch.long, device=dev), float(cg["floor_z"]),
                                   torch.tensor(np.asarray(cg.get("still", np.ones(len(cg["frames"]), bool))), dtype=torch.bool, device=dev)))
    params = [{"params": [local_aa, root_t], "lr": lr}]
    mask = torch.tensor([1.0 if n in cam_free else 0.0 for n in ("yaw", "k", "elev", "dist")], dtype=f64, device=dev)
    for pv in prepared:
        pv["orbit_mask"] = mask
        if pv["learn"]:
            params.append({"params": [pv["orbit"]], "lr": lr * 0.25})
            if cam_drift:
                params.append({"params": [pv["cam_aa"], pv["cam_t"]], "lr": lr * 0.1})
    m0 = prepared[0]["model"]

    def body_world(aa, rt):
        D, P = m0.fk(aa, rt)
        return D, P

    def project_view(pv, D, P):
        m = pv["model"]
        Dk = D[pv["fm"]][:, m.bidx]
        Pk = P[pv["fm"]][:, m.bidx]
        rel = m.rest[:, None, :] - m.heads[m.bidx]
        moved = torch.einsum("tnkij,nkj->tnki", Dk, rel) + Pk
        v_arm = (m.wk[None, :, :, None] * moved).sum(2)
        v_world = v_arm @ m.A_rot.T + m.A_t
        if pv["learn"]:
            R, t = orbit_correct(pv)
        else:
            R, t = pv["R0"], pv["t0"]
        c = torch.einsum("tij,tnj->tni", R, v_world) + t[:, None, :]
        z = (-c[..., 2]).clamp_min(1e-6)
        return torch.stack([pv["cx"] + pv["f"] * c[..., 0] / z, pv["cy"] - pv["f"] * c[..., 1] / z], -1), v_world

    def orbit_correct(pv):
        """Apply (yaw0, k, elev, logdist) + per-frame drift to the base trajectory, rotating about the subject centre."""
        o = pv["orbit"] * pv["orbit_mask"]
        yaw0, k, elev, logd = o[0], 1.0 + o[1], o[2], o[3]
        R_cw = pv["R0"].transpose(1, 2)                          # camera -> world
        pos = -torch.einsum("tij,tj->ti", R_cw, pv["t0"])          # camera positions
        c = pv["center"]
        ang = yaw0 + k * pv["orbit_angles"]                        # k scales the requested arc (0 = static)
        ca, sa = torch.cos(ang), torch.sin(ang)
        zero, one = torch.zeros_like(ca), torch.ones_like(ca)
        Rz = torch.stack([torch.stack([ca, -sa, zero], -1), torch.stack([sa, ca, zero], -1), torch.stack([zero, zero, one], -1)], -2)
        rel = pos - c
        rel = torch.einsum("tij,tj->ti", Rz, rel)
        R_cw = Rz @ R_cw
        # elevation about the horizontal axis perpendicular to the view direction
        up = torch.tensor([0.0, 0.0, 1.0], dtype=rel.dtype, device=rel.device)
        h = torch.cross(up.expand_as(rel), rel, dim=-1)
        h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        Re = axis_angle_to_matrix(h * elev)
        rel = torch.einsum("tij,tj->ti", Re, rel)
        R_cw = Re @ R_cw
        rel = rel * torch.exp(logd)
        pos = c + rel
        if cam_drift:
            R_cw = axis_angle_to_matrix(pv["cam_aa"]) @ R_cw
            pos = pos + pv["cam_t"]
        R_wc = R_cw.transpose(1, 2)
        t_wc = -torch.einsum("tij,tj->ti", R_wc, pos)
        return R_wc, t_wc

    with torch.no_grad():
        D, P = body_world(local_aa, root_t)
        for pv in prepared:
            px, _ = project_view(pv, D, P)
            pv["char"] = float(px[0, :, 1].max() - px[0, :, 1].min()) or 1.0
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr * 0.05)
    huber = torch.nn.HuberLoss(reduction="none", delta=huber_px)
    for it in range(iters):
        opt.zero_grad()
        D, P = body_world(local_aa, root_t)
        l_rep = 0.0
        v_world0 = None
        l_p3d = 0.0
        k3d = 0
        for pv in prepared:
            px, vw = project_view(pv, D, P)
            v_world0 = vw if v_world0 is None else v_world0
            l_rep = l_rep + pv["weight"] * (huber(px, pv["tr"]).sum(-1) * pv["vis"]).sum() / pv["vis"].sum().clamp_min(1.0) / pv["char"]
            if p3d is not None and not pv["learn"]:
                diff = vw - p3d[k3d]
                k3d += 1
                if prior3d_depth_only:
                    l_p3d = l_p3d + ((diff @ m0.view_axis) ** 2).mean()
                else:
                    l_p3d = l_p3d + (diff ** 2).sum(-1).mean()
        l_rep = l_rep / sum(pv["weight"] for pv in prepared)
        if smooth_order == 2:
            l_smooth = ((local_aa[2:] - 2 * local_aa[1:-1] + local_aa[:-2]) ** 2).sum(-1).mean() \
                + w_root * ((root_t[2:] - 2 * root_t[1:-1] + root_t[:-2]) ** 2).sum(-1).mean()
        else:
            l_smooth = ((local_aa[1:] - local_aa[:-1]) ** 2).sum(-1).mean() + w_root * ((root_t[1:] - root_t[:-1]) ** 2).sum(-1).mean()
        l_prior = (local_aa ** 2).sum(-1).mean() + w_root * (root_t ** 2).sum(-1).mean()
        loss = l_rep + w_smooth * l_smooth + w_prior * l_prior
        if profile_prior is not None:
            loss = loss + profile_prior(local_aa, D, P)
        if reference is not None:
            # Rotation-space action coherence, stronger where observations are missing.
            discrepancy = (axis_angle_to_matrix(local_aa)-reference[0]).square().sum((-1,-2))
            loss = loss + (discrepancy*reference[1]).mean()
        loss = loss + w_twist * (((local_aa * m0.bone_dir[None]).sum(-1)) ** 2).mean()
        if hinge_axes is not None and w_hinge > 0:  # local rotation should stay about each bone's dominant axis
            ax = torch.tensor(hinge_axes, dtype=f64, device=dev)          # (B,3) unit, zero rows = unconstrained
            off = local_aa - (local_aa * ax[None]).sum(-1, keepdim=True) * ax[None]
            constrained = ax.square().sum(-1) > 0
            loss = loss + w_hinge * ((off ** 2).sum(-1) * constrained[None]).mean()
        loss = loss + w_floor * (torch.relu(m0.floor_z - v_world0[..., 2]) ** 2).mean() / (rig.diag ** 2)
        loss = loss + w_depth * ((root_t @ m0.view_axis) ** 2).mean() / (rig.diag ** 2)
        if contact_models:
            l_c = 0.0
            for cm, fr, floor_z, still in contact_models:
                Dk = D[fr][:, cm.bidx]
                Pk = P[fr][:, cm.bidx]
                rel = cm.rest[:, None, :] - cm.heads[cm.bidx]
                moved = torch.einsum("tnkij,nkj->tnki", Dk, rel) + Pk
                vw = ((cm.wk[None, :, :, None] * moved).sum(2)) @ cm.A_rot.T + cm.A_t      # (F,k,3)
                # lowest point of the foot sits on the floor, and the foot does not move while planted
                lowest = vw[..., 2].min(dim=1).values
                l_c = l_c + ((lowest - floor_z) ** 2).mean()
                consecutive = ((fr[1:] - fr[:-1]) == 1) & still[1:] & still[:-1]
                if consecutive.any():
                    step = (vw[1:] - vw[:-1])[consecutive]
                    l_c = l_c + (step ** 2).sum(-1).mean()
            loss = loss + w_contact * l_c / (rig.diag ** 2)
        if p3d is not None and k3d:
            loss = loss + w_prior3d * l_p3d / k3d / (rig.diag ** 2)
        if anchor_models:
            l_a = 0.0
            for am, fr, tg in anchor_models:
                Dk = D[fr][:, am.bidx]
                Pk = P[fr][:, am.bidx]
                rel = am.rest[:, None, :] - am.heads[am.bidx]
                moved = torch.einsum("tnkij,nkj->tnki", Dk, rel) + Pk
                vw = ((am.wk[None, :, :, None] * moved).sum(2)) @ am.A_rot.T + am.A_t
                l_a = l_a + ((vw.mean(1) - tg) ** 2).sum(-1).mean()
            loss = loss + w_anchor * l_a / len(anchor_models) / (rig.diag ** 2)
        if sil is not None:
            pick = torch.randperm(sil["frames"].shape[0], device=dev)[:sil_batch]
            gframes = sil["frames"][pick]
            fm_ = sil["full"]
            Dk = D[gframes][:, fm_.bidx]
            Pk = P[gframes][:, fm_.bidx]
            rel = fm_.rest[:, None, :] - fm_.heads[fm_.bidx]
            moved = torch.einsum("tnkij,nkj->tnki", Dk, rel) + Pk
            vw = ((fm_.wk[None, :, :, None] * moved).sum(2)) @ fm_.A_rot.T + fm_.A_t          # (K,V,3)
            meshes = Meshes(verts=vw.float(), faces=sil["faces"][None].expand(vw.shape[0], -1, -1))
            alpha = sil["renderer"](meshes)[..., 3].to(f64)                                   # (K,h,w)
            m = sil["masks"][pick]
            l_sil = 0.0
            if sil_mode in ("iou", "both"):
                inter = (alpha * m).sum((1, 2))
                union = (alpha + m - alpha * m).sum((1, 2)).clamp_min(1.0)
                l_sil = l_sil + (1.0 - inter / union).mean()
            if sil_mode in ("dt", "both"):  # rendered pixels outside the mask are pulled toward it from any distance
                l_sil = l_sil + 10.0 * (alpha * sil["dt"][pick]).sum((1, 2)).div(alpha.sum((1, 2)).clamp_min(1.0)).mean()
            loss = loss + w_sil * l_sil
        for pv in prepared:
            if pv["learn"] and cam_drift:  # per-frame drift: smooth AND small (the shared offset carries the real correction)
                loss = loss + w_cam_smooth * (((pv["cam_aa"][1:] - pv["cam_aa"][:-1]) ** 2).sum(-1).mean()
                                              + ((pv["cam_t"][1:] - pv["cam_t"][:-1]) ** 2).sum(-1).mean() / (rig.diag ** 2)
                                              + 0.2 * ((pv["cam_aa"] ** 2).sum(-1).mean() + (pv["cam_t"] ** 2).sum(-1).mean() / (rig.diag ** 2)))
        loss.backward()
        opt.step()
        sched.step()
        if log and (it % 100 == 0 or it == iters - 1):
            log(f"ik iter {it}: reproj {float(l_rep.detach()) * prepared[0]['char']:.2f}px")
    with torch.no_grad():
        D, P = body_world(local_aa, root_t)
        px, _ = project_view(prepared[0], D, P)
        e = (px - prepared[0]["tr"]).norm(dim=-1)
        mm = prepared[0]["vis"] > 0.99
        per_frame = [float(e[t][mm[t]].median()) if mm[t].any() else float("nan") for t in range(px.shape[0])]
        med = float(e[mm].median())
        R_world = D.detach().cpu().numpy()
        t_all = (P - m0.heads[None]).detach().cpu().numpy()
        view_stats = []
        for pv in prepared:
            pxv, _ = project_view(pv, D, P)
            ev = (pxv - pv["tr"]).norm(dim=-1)
            mv = pv["vis"] > 0.99
            view_stats.append({"reproj_px_median": float(ev[mv].median()), "char_height_px": pv["char"],
                               "orbit_yaw0_deg": float(np.degrees(pv["orbit"][0].item())) if pv["learn"] else 0.0,
                               "orbit_k": float(1.0 + pv["orbit"][1].item()) if pv["learn"] else 1.0,
                               "orbit_elev_deg": float(np.degrees(pv["orbit"][2].item())) if pv["learn"] else 0.0,
                               "orbit_dist_scale": float(torch.exp(pv["orbit"][3]).item()) if pv["learn"] else 1.0,
                               "cam_rot_deg_drift_max": float(np.degrees(pv["cam_aa"].norm(dim=-1).max().item())) if pv["learn"] else 0.0})
    bvh = build_bvh(rig, R_world, t_all, fps)
    out_bvh.parent.mkdir(parents=True, exist_ok=True)
    bvhlib.write(bvh, out_bvh)
    res = IKResult(bvh_path=out_bvh, R_world=R_world, t_root=t_all, reproj_px_median=med, reproj_px_mean=float(e[mm].mean()),
                   char_height_px=prepared[0]["char"], reproj_norm=med / prepared[0]["char"], per_frame_px=per_frame,
                   n_tracks=sum(len(v["vert_idx"]) for v in views), iters=iters)
    res.view_stats = view_stats  # type: ignore[attr-defined]
    return res


# ----------------------------------------------------------------------------- foot contacts
def foot_groups(rig: RigData, band: float = 0.06, min_verts: int = 6) -> list[dict]:
    """Groups of rest-pose vertices near the floor, one per dominant bone: the parts that can touch the ground."""
    v = rig.verts_world
    floor = float(v[:, 2].min())
    height = float(v[:, 2].max() - floor) or 1.0
    low = np.where(v[:, 2] <= floor + band * height)[0]
    dom = rig.weights.argmax(1)
    groups = []
    for b in np.unique(dom[low]):
        ix = low[dom[low] == b]
        if len(ix) >= min_verts:
            groups.append({"bone": int(b), "vert_idx": ix, "floor_z": floor})
    return groups


def detect_contacts(rig: RigData, groups: list[dict], vert_idx: np.ndarray, tracks: np.ndarray, visibility: np.ndarray,
                    char_height_px: float, band: float = 0.015, speed_thresh: float = 0.004, min_run: int = 2,
                    vis_min: float = 0.5) -> list[dict]:
    """Frames where each foot group is on the ground.

    Ground contact = the foot's lowest tracked point is within `band` (fraction of the character's height) of the
    lowest position that foot reaches in the clip. That holds for in-place cycles (the paw slides but stays on the
    floor) and for travelling gaits. Frames where the paw is also still in the image (< speed_thresh heights/frame)
    are marked `still` and get a zero-velocity constraint on top of the floor constraint."""
    pos = {int(v): k for k, v in enumerate(vert_idx)}
    out = []
    T = tracks.shape[0]
    for g in groups:
        cols = [pos[int(i)] for i in g["vert_idx"] if int(i) in pos]
        if len(cols) < 3:
            continue
        pts = tracks[:, cols]
        vis = visibility[:, cols] >= vis_min
        lowest_y = np.array([pts[t][vis[t], 1].max() if vis[t].sum() >= 2 else np.nan for t in range(T)])
        if np.isnan(lowest_y).mean() > 0.8:
            continue
        y_ground = np.nanpercentile(lowest_y, 97)
        on_ground = lowest_y >= y_ground - band * char_height_px
        vel = np.linalg.norm(pts[1:] - pts[:-1], axis=2)
        speed = np.array([vel[t][vis[t] & vis[t + 1]].mean() if (vis[t] & vis[t + 1]).sum() >= 3 else np.nan for t in range(T - 1)])
        still = np.zeros(T, bool)
        for t in range(T - 1):
            if speed[t] / char_height_px < speed_thresh:
                still[t] = still[t + 1] = True
        frames = []
        run = []
        for t in range(T):
            if on_ground[t] and not np.isnan(lowest_y[t]):
                run.append(t)
            else:
                if len(run) >= min_run:
                    frames.extend(run)
                run = []
        if len(run) >= min_run:
            frames.extend(run)
        if frames:
            frames = np.array(frames)
            out.append({**g, "frames": frames, "still": still[frames], "tracked_cols": cols})
    return out


def smooth_around(R_world: np.ndarray, t_all: np.ndarray, centers: list[int], half_window: int = 10, sigma: float = 4.0):
    """Ease the motion in a band around given frames (clip cuts): Gaussian-blend bone rotations (as rotation vectors)
    and pivot translations over +-half_window frames. Cosmetic: spreads a generated clip's abrupt start over a few
    frames so the exported animation does not lurch at the seam."""
    from scipy.spatial.transform import Rotation
    T, B = R_world.shape[:2]
    R_out, t_out = R_world.copy(), t_all.copy()
    rv = np.stack([Rotation.from_matrix(R_world[:, b]).as_rotvec() for b in range(B)], axis=1)  # (T,B,3)
    for c in centers:
        lo, hi = max(0, c - half_window), min(T - 1, c + half_window)
        for t in range(lo, hi + 1):
            w = np.exp(-0.5 * ((np.arange(lo, hi + 1) - t) / sigma) ** 2)
            w /= w.sum()
            # blend strength fades with distance from the cut so the band's edges stay untouched
            a = np.exp(-0.5 * ((t - c) / (half_window / 2.0)) ** 2)
            rv_s = np.tensordot(w, rv[lo:hi + 1], axes=(0, 0))
            t_s = np.tensordot(w, t_all[lo:hi + 1], axes=(0, 0))
            rv_t = (1 - a) * rv[t] + a * rv_s
            t_out[t] = (1 - a) * t_all[t] + a * t_s
            R_out[t] = np.stack([Rotation.from_rotvec(rv_t[b]).as_matrix() for b in range(B)])
    return R_out, t_out


def hinge_axes_from_motion(R_world: np.ndarray, parents: np.ndarray, min_angle_deg: float = 3.0, min_ratio: float = 3.0) -> np.ndarray:
    """Dominant local rotation axis per bone from a solved motion (PCA of local rotation vectors). Bones that barely
    move, or whose motion is not clearly one-axis (largest/second singular value below min_ratio), get a zero row."""
    from scipy.spatial.transform import Rotation
    T, B = R_world.shape[:2]
    axes = np.zeros((B, 3))
    for b in range(B):
        p = int(parents[b])
        loc = np.array([Rotation.from_matrix(R_world[t, b] if p < 0 else R_world[t, p].T @ R_world[t, b]).as_rotvec() for t in range(T)])
        if np.degrees(np.linalg.norm(loc, axis=1)).max() < min_angle_deg:
            continue
        u, sv, vt = np.linalg.svd(loc - loc.mean(0), full_matrices=False)
        if sv[0] / max(sv[1], 1e-9) >= min_ratio:
            axes[b] = vt[0]
    return axes


def track_point_weights(residual_px: np.ndarray, visibility: np.ndarray, char_height_px: float, vis_min: float = 0.5,
                        soft_start: float = 0.01, hard: float = 0.04, part_ids: np.ndarray | None = None,
                        part_factor: float = 1.5) -> np.ndarray:
    """IRLS-style per-point weights from a first solve: points whose median reprojection residual (over visible
    frames) exceeds soft_start * character height are down-weighted, above `hard` they are dropped.

    With ``part_ids`` (one label per point, e.g. the vertex's dominant bone) the soft threshold is raised to
    ``part_factor`` x that part's own median residual: a whole limb the first pass fitted badly (a fast leg) keeps its
    points, only outliers within the part are dropped."""
    m = visibility >= vis_min
    med = np.array([np.median(residual_px[:, i][m[:, i]]) if m[:, i].any() else np.inf for i in range(residual_px.shape[1])])
    r = med / char_height_px
    start = np.full(len(r), soft_start)
    if part_ids is not None:
        part_ids = np.asarray(part_ids)
        for p in np.unique(part_ids):
            sel = (part_ids == p) & np.isfinite(r)
            if sel.any():
                start[part_ids == p] = max(soft_start, part_factor * float(np.median(r[sel])))
    w = np.clip(1.0 - (r - start) / (hard - soft_start), 0.0, 1.0)
    return w


def reject_part_jumps(tracks: np.ndarray, visibility: np.ndarray, pred_px_all: np.ndarray, vert_idx: np.ndarray,
                      part_of_vertex: np.ndarray, char_height_px: float, vis_min: float = 0.5, min_resid: float = 0.02,
                      ratio: float = 0.5, k: int = 12) -> tuple[np.ndarray, int]:
    """Per-frame visibility cleanup from a first solve. A visible track that sits far from its own vertex's predicted
    pixel but close to the predicted surface of a *different* part (the other leg, the belly) has jumped parts;
    it is marked invisible on that frame so pass 2 stops pulling the part toward the wrong pixels.

    pred_px_all: (Tv, V, 2) predicted pixels of every mesh vertex on the view's frames. Returns (visibility, n)."""
    from scipy.spatial import cKDTree
    vis = visibility.copy()
    part_of_vertex = np.asarray(part_of_vertex)
    own = part_of_vertex[vert_idx]
    n_rej = 0
    for t in range(tracks.shape[0]):
        r_own = np.linalg.norm(tracks[t] - pred_px_all[t][vert_idx], axis=1)
        cand = np.where((visibility[t] >= vis_min) & (r_own > min_resid * char_height_px))[0]
        if len(cand) == 0:
            continue
        V = pred_px_all.shape[1]
        d, j = cKDTree(pred_px_all[t]).query(tracks[t][cand], k=min(k, V))
        d, j = np.atleast_2d(d), np.atleast_2d(j)
        valid = j < V
        other = valid & (part_of_vertex[np.where(valid, j, 0)] != own[cand][:, None])
        d_other = np.where(other, d, np.inf).min(1)
        bad = d_other < ratio * r_own[cand]
        vis[t, cand[bad]] = 0.0
        n_rej += int(bad.sum())
    return vis, n_rej


def pass2_inputs(rig: RigData, views: list[dict], res, *, weights: str = "global", reassign: bool = False, hard_rejections: bool = False, log=None) -> list[dict]:
    """Prepare the second solve from the first: per-point weights (``weights``: "global" | "part" | "none") and,
    with ``reassign``, per-frame visibility cleaned of tracks that jumped to another body part. Views with a learned
    camera are left alone. Modifies and returns ``views``."""
    from .fit import lbs
    part = rig.weights.argmax(1)
    for v in views:
        if v.get("learn_camera"):
            continue
        fm = np.asarray(v["frame_map"])
        cams = v["cams"]
        pred = np.stack([(cams[k] if isinstance(cams, list) else cams).project(
            rig.arm_to_world(lbs(rig.verts_arm, rig.weights, rig.heads, res.R_world[t], res.t_root[t]))) for k, t in enumerate(fm)])
        if reassign:
            old_visibility = v["visibility"].copy()
            v["visibility"], n = reject_part_jumps(v["tracks"], v["visibility"], pred, v["vert_idx"], part, res.char_height_px)
            if hard_rejections:
                mask = np.asarray(v.get("observation_mask", np.ones_like(old_visibility, dtype=bool)))
                v["observation_mask"] = mask & ~((old_visibility >= .5) & (v["visibility"] < .5))
            if log:
                log(f"pass 2: dropped {n} track-frames that had jumped to another body part")
        if weights != "none":
            resid = np.linalg.norm(pred[:, v["vert_idx"]] - v["tracks"], axis=2)
            v["point_weights"] = track_point_weights(resid, v["visibility"], res.char_height_px,
                                                     part_ids=part[v["vert_idx"]] if weights == "part" else None)
    return views
