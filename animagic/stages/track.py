"""2D tracking of known mesh vertices, with re-seeding of parts that were hidden in the first frame.

Round 0 seeds CoTracker on the vertices visible in the rest-pose render (frame 0). After a provisional IK solve,
the animated mesh is projected at a few later frames; vertices that are visible there but were never tracked get
new queries at that frame, tracked forward and backward. Every round adds observations; the final IK uses all.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .. import vcache
from ..blender_runner import run_script
from ..camera import PinholeCamera
from ..config import Settings
from ..media import probe
from ..rig import RigData
from .fit import lbs
from .ik import reject_duplicate_tracks, safe_points, solve_ik


def merge(parts: list[dict]) -> dict:
    return {"tracks": np.concatenate([p["tracks"] for p in parts], axis=1),
            "visibility": np.concatenate([p["visibility"] for p in parts], axis=1),
            "vert_idx": np.concatenate([p["vert_idx"] for p in parts]),
            "t0": np.concatenate([p["t0"] for p in parts]),
            "observation_mask": np.concatenate([p.get("observation_mask", np.ones_like(p["visibility"], dtype=bool)) for p in parts], axis=1)}


def _rgb_to_hue_sat(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hue in [0,1) and saturation of (N,3) 0..1 RGB."""
    mx, mn = rgb.max(1), rgb.min(1)
    d = mx - mn
    sat = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    h = np.zeros(len(rgb))
    ok = d > 1e-6
    rm, gm, bm = ok & (mx == r), ok & (mx == g) & (mx != r), ok & (mx == b) & (mx != r) & (mx != g)
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = (b - r)[gm] / d[gm] + 2
    h[bm] = (r - g)[bm] / d[bm] + 4
    return (h / 6.0) % 1.0, sat


def colour_filter(settings: Settings, video: Path, tracks_native: np.ndarray, visibility: np.ndarray, part_names: list[str],
                  colours: dict, *, hue_tol: float = 0.09, sat_min: float = 0.22, vis_min: float = 0.5) -> tuple[np.ndarray, dict]:
    """With the tracking texture every bone has its own hue. A visible track whose pixel is grey (background) or
    carries another part's hue is not on its part any more: mark it invisible there. Frames are streamed from
    ffmpeg at native resolution. Returns (visibility, stats)."""
    def srgb(c):
        c = np.asarray(c, dtype=np.float64)
        return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0.0), 1 / 2.4) - 0.055)
    hue_of = {n: float(_rgb_to_hue_sat(srgb(c)[None])[0][0]) for n, c in colours.items()}
    own = np.array([hue_of.get(n, np.nan) for n in part_names])
    info = probe(settings, video)
    W, H = int(info["width"]), int(info["height"])
    ffmpeg = getattr(settings, "ffmpeg_bin", None) or "ffmpeg"
    proc = subprocess.Popen([ffmpeg, "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=W * H * 3)
    vis = visibility.copy()
    T = tracks_native.shape[0]
    n_bg = n_other = n_checked = 0
    try:
        for t in range(T):
            buf = proc.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            idx = np.where((visibility[t] >= vis_min) & np.isfinite(own))[0]
            if len(idx) == 0:
                continue
            x = np.clip(np.rint(tracks_native[t, idx, 0]).astype(int), 0, W - 1)
            y = np.clip(np.rint(tracks_native[t, idx, 1]).astype(int), 0, H - 1)
            # 3x3 median around the track keeps a single noisy pixel from deciding
            patch = np.stack([frame[np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1)
            rgb = np.median(patch, axis=1) / 255.0
            hue, sat = _rgb_to_hue_sat(rgb)
            dh = np.abs(hue - own[idx])
            dh = np.minimum(dh, 1.0 - dh)
            bg = sat < sat_min
            other = (~bg) & (dh > hue_tol)
            vis[t, idx[bg | other]] = 0.0
            n_bg += int(bg.sum()); n_other += int(other.sum()); n_checked += len(idx)
    finally:
        proc.stdout.close()
        proc.wait()
    return vis, {"checked": n_checked, "dropped_background": n_bg, "dropped_other_part": n_other,
                 "dropped_fraction": float((n_bg + n_other) / max(n_checked, 1))}


def crop_windows(tracks_v: np.ndarray, visibility: np.ndarray, width: int, height: int, *, margin: float = 0.15,
                 aspect: float | None = None, vis_min: float = 0.5, smooth_sigma: float = 3.0) -> dict:
    """Per-frame origins of a fixed-size window (video pixels) that follows the tracked character, sized to the
    character's largest per-frame extent plus a margin. CoTracker squashes any input to 512x384, so the window is
    free-aspect by default (a long animal still gets the full vertical magnification). Frames with too few visible
    points are interpolated."""
    T = tracks_v.shape[0]
    centers = np.full((T, 2), np.nan)
    ext = np.zeros((T, 2))
    for t in range(T):
        pts = tracks_v[t][visibility[t] >= vis_min]
        if len(pts) >= 5:
            mn, mx = pts.min(0), pts.max(0)
            centers[t] = (mn + mx) / 2
            ext[t] = mx - mn
    ok = np.isfinite(centers[:, 0])
    if not ok.any():
        return {"origins": np.zeros((T, 2), int), "size": (int(width), int(height)), "magnification": 1.0}
    for k in range(2):
        centers[:, k] = np.interp(np.arange(T), np.where(ok)[0], centers[ok, k])
    e = ext[ok].max(0) * (1 + 2 * margin)
    if aspect:
        w = min(float(max(e[0], e[1] * aspect)), float(width))
        h = min(w / aspect, float(height))
        w = min(w, h * aspect)
    else:
        w, h = min(float(e[0]), float(width)), min(float(e[1]), float(height))
    if smooth_sigma > 0 and T > 1:
        kern = np.exp(-0.5 * (np.arange(-3 * int(smooth_sigma), 3 * int(smooth_sigma) + 1) / smooth_sigma) ** 2)
        kern /= kern.sum()
        pad = len(kern) // 2
        for k in range(2):
            centers[:, k] = np.convolve(np.pad(centers[:, k], pad, mode="edge"), kern, mode="valid")
    origins = np.rint(centers - np.array([w, h]) / 2).astype(int)
    origins[:, 0] = np.clip(origins[:, 0], 0, int(width - w))
    origins[:, 1] = np.clip(origins[:, 1], 0, int(height - h))
    return {"origins": origins, "size": (int(round(w)), int(round(h))), "magnification": float(np.sqrt((width / w) * (height / h))),
            "magnification_xy": [float(width / w), float(height / h)]}


def track_clip(settings: Settings, backend, *, video: Path, queries0: dict, out_dir: Path, rig: RigData,
               rigged_glb: Path, cameras_json: Path, view: str, context: dict, log=print,
               rounds: int | None = None, reseed_every: int | None = None, reseed_max: int | None = None,
               colours_json: Path | None = None) -> dict:
    rounds = settings.track_reseed_rounds if rounds is None else rounds
    reseed_every = settings.track_reseed_every if reseed_every is None else reseed_every
    reseed_max = settings.track_reseed_max if reseed_max is None else reseed_max
    out_dir.mkdir(parents=True, exist_ok=True)
    params = json.load(open(cameras_json))["cameras"][view]
    cam = PinholeCamera.from_blender(params)
    part = rig.weights.argmax(1)
    char_h = float(np.ptp(cam.project(rig.verts_world)[:, 1])) or 1.0
    margin = settings.seed_margin * char_h
    colours = json.load(open(colours_json)) if (colours_json and Path(colours_json).exists() and settings.track_colour_filter) else None
    depth0 = -(rig.verts_world @ cam.R_wc.T + cam.t_wc)[:, 2]
    # video models do not always return the first frame's resolution (H3 gives 1344x768 for a 1280x720 seed);
    # tracking happens in video pixels, everything else in the render's pixels
    info_v = probe(settings, video)
    sx, sy = info_v["width"] / params["resolution"][0], info_v["height"] / params["resolution"][1]
    to_video = np.array([sx, sy], np.float32)

    colour_stats: list[dict] = []

    def track_scaled(qpath: Path, out: Path, ctx: dict) -> dict:
        z = np.load(backend.track(video, qpath, out, max_width=settings.track_max_width, **ctx))
        tr_ = {"tracks": z["tracks"].astype(np.float64) / to_video, "visibility": z["visibility"].astype(np.float64), "fps": float(z["fps"])}
        tr_["observation_mask"] = np.ones_like(tr_["visibility"], dtype=bool)
        if colours is not None:
            original_visibility = tr_["visibility"].copy()
            names = [rig.bone_names[part[i]] for i in np.load(qpath)["vert_idx"]]
            tr_["visibility"], st = colour_filter(settings, video, z["tracks"].astype(np.float64), tr_["visibility"], names, colours)
            tr_["observation_mask"] &= ~((original_visibility >= .5) & (tr_["visibility"] < .5))
            colour_stats.append(st)
            log(f"colour filter: dropped {st['dropped_fraction'] * 100:.1f}% of visible track-frames "
                f"({st['dropped_background']} on background, {st['dropped_other_part']} on another part)")
        return tr_

    q0 = out_dir / "queries_r0.npz"
    np.savez(q0, pixels=(queries0["pixels"] * to_video).astype(np.float32), vert_idx=queries0["vert_idx"],
             t=np.zeros(len(queries0["vert_idx"]), np.float32))
    tr = track_scaled(q0, out_dir / "r0", context)
    fps = float(tr["fps"])
    T = tr["tracks"].shape[0]
    info = {"fps": fps, "frames": T, "video_scale": [float(sx), float(sy)],
            "rounds": [{"round": 0, "new_points": int(len(queries0["vert_idx"])),
                        "visible_fraction": float((tr["visibility"] >= 0.5).mean())}]}
    if settings.track_crop:
        # CoTracker resizes every clip to 512x384 internally, so a character filling half the frame is tracked at
        # ~170 px tall. Re-track inside a stabilized 4:3 window that follows the character (window from round 0).
        cw = crop_windows(tr["tracks"] * to_video, tr["visibility"], info_v["width"], info_v["height"],
                          margin=settings.track_crop_margin)
        np.savez(out_dir / "crop.npz", origins=cw["origins"], size=cw["size"])
        context = {**context, "crop": str(out_dir / "crop.npz")}
        tr = track_scaled(q0, out_dir / "r0_crop", context)
        info["crop"] = {"size": [int(v) for v in cw["size"]], "magnification": cw["magnification"], "magnification_xy": cw["magnification_xy"],
                        "visible_fraction": float((tr["visibility"] >= 0.5).mean())}
        log(f"re-tracked in a stabilized {cw['size'][0]}x{cw['size'][1]} crop ({cw['magnification_xy'][0]:.2f}x / {cw['magnification_xy'][1]:.2f}x magnification)")
    parts = [{"tracks": tr["tracks"], "visibility": tr["visibility"], "vert_idx": queries0["vert_idx"],
              "t0": np.zeros(len(queries0["vert_idx"]), int), "observation_mask": tr["observation_mask"]}]
    for r in range(1, rounds + 1):
        m = merge(parts)
        res = solve_ik(rig, cam, m["vert_idx"], m["tracks"], m["visibility"], fps, out_dir / f"ik_r{r - 1}.bvh",
                       iters=max(150, settings.ik_iters // 2), observation_mask=m["observation_mask"] if settings.hard_track_rejections else None)
        frames = [f for f in range(1 + reseed_every, T + 1, reseed_every)]
        if not frames:
            break
        # Keep the rig's vertex domain: a GLB export/import can split or reorder seam vertices.
        posed = np.stack([rig.arm_to_world(lbs(rig.verts_arm, rig.weights, rig.heads,
                                              res.R_world[f - 1], res.t_root[f - 1])) for f in frames])
        cache_path = out_dir / f"pose_r{r - 1}.npz"
        vcache.save(cache_path, posed, rig.faces, fps=fps, up="z", extra={"frames": frames})
        proj = run_script(settings, "project_vertices", cache=str(cache_path), cameras=str(cameras_json), view=view,
                          out=str(out_dir / f"reseed_r{r}.npz"), frames=",".join(str(f) for f in frames))
        z = np.load(out_dir / f"reseed_r{r}.npz")
        tracked = set(int(i) for i in m["vert_idx"])
        rng = np.random.default_rng(r)
        new_pix, new_idx, new_t = [], [], []
        per_frame = max(1, reseed_max // len(frames))
        for k, f in enumerate(frames):
            cand = safe_points(z["pixels"][k], z["visible"][k], part, rig.parents, margin) if margin > 0 else np.where(z["visible"][k])[0]
            cand = np.array([c for c in cand if int(c) not in tracked])
            if len(cand) == 0:
                continue
            if len(cand) > per_frame:
                cand = np.sort(rng.choice(cand, per_frame, replace=False))
            new_pix.append(z["pixels"][k][cand])
            new_idx.append(cand)
            new_t.append(np.full(len(cand), f - 1, np.float32))  # scene frame f -> video frame f-1
            tracked.update(int(c) for c in cand)
        if not new_idx:
            log(f"reseed round {r}: nothing new visible")
            break
        qpath = out_dir / f"queries_r{r}.npz"
        np.savez(qpath, pixels=(np.concatenate(new_pix) * to_video).astype(np.float32), vert_idx=np.concatenate(new_idx),
                 t=np.concatenate(new_t))
        tr = track_scaled(qpath, out_dir / f"r{r}", {**context, "backward": True})
        parts.append({"tracks": tr["tracks"], "visibility": tr["visibility"],
                      "vert_idx": np.concatenate(new_idx), "t0": np.concatenate(new_t).astype(int),
                      "observation_mask": tr["observation_mask"]})
        info["rounds"].append({"round": r, "new_points": int(len(np.concatenate(new_idx))), "reseed_frames": frames,
                               "visible_fraction": float((tr["visibility"] >= 0.5).mean()),
                               "provisional_reproj_px": res.reproj_px_median})
        log(f"reseed round {r}: +{len(np.concatenate(new_idx))} points from {len(frames)} frames "
            f"(provisional fit {res.reproj_px_median:.1f}px)")
    m = merge(parts)
    if settings.track_dedupe:
        original_visibility = m["visibility"].copy()
        m["visibility"], n_dup = reject_duplicate_tracks(m["tracks"], m["visibility"], m["vert_idx"], part, rig.parents, depth0, char_h)
        m["observation_mask"] &= ~((original_visibility >= .5) & (m["visibility"] < .5))
        info["duplicate_track_frames_dropped"] = int(n_dup)
        log(f"dropped {n_dup} track-frames of far limbs that duplicated the near limb")
    if colour_stats:
        info["colour_filter"] = colour_stats
    out = out_dir / "tracks.npz"
    np.savez_compressed(out, tracks=m["tracks"].astype(np.float32), visibility=m["visibility"].astype(np.float32),
                        vert_idx=m["vert_idx"], t0=m["t0"], fps=np.float64(fps), observation_mask=m["observation_mask"])
    info.update({"tracks": str(out), "n_points": int(m["tracks"].shape[1]),
                 "visible_fraction": float((m["visibility"] >= 0.5).mean()),
                 "coverage_bones": int(len(set(rig.weights.argmax(1)[m["vert_idx"]])))})
    return info


def load_tracks(path: Path) -> dict:
    """Load rejection masks, recovering older ones only from matching raw evidence.

    A tracker occlusion is uncertain; an observation explicitly removed by a
    downstream filter is rejected. Old merged caches conflated the two. Verify
    query order AND track coordinates before recovering from cached rounds.
    Original cache files are never rewritten.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as source:
        data = dict(source)
    if "observation_mask" in data:
        if data["observation_mask"].shape != data["visibility"].shape:
            raise ValueError("Invalid cached observation mask shape")
        return data
    queries = sorted(path.parent.glob("queries_r*.npz"), key=lambda p: int(p.stem.split("_r")[-1]))
    if not queries:
        return data
    for first in ("r0_crop", "r0"):
        raw_vis, raw_tracks, ids = [], [], []
        try:
            for query in queries:
                number = int(query.stem.split("_r")[-1])
                raw_path = path.parent/(first if number == 0 else f"r{number}")/"tracks.npz"
                with np.load(query, allow_pickle=False) as q, np.load(raw_path, allow_pickle=False) as raw:
                    ids.append(q["vert_idx"])
                    raw_vis.append(raw["visibility"])
                    raw_tracks.append(raw["tracks"])
            raw = np.concatenate(raw_tracks, axis=1).astype(float)
            merged = data["tracks"].astype(float)
            if raw.shape != merged.shape or not np.array_equal(np.concatenate(ids), data["vert_idx"]):
                continue
            # Raw tracks use video pixels; merged tracks use render pixels.
            denominator = (merged**2).sum(axis=(0, 1))
            scale = (raw*merged).sum(axis=(0, 1))/np.maximum(denominator, 1e-9)
            if not np.isfinite(raw).all() or not np.isfinite(merged).all() or not (scale > 0).all() or np.max(np.abs(raw-merged*scale)) > 1e-3:
                continue
            visibility = np.concatenate(raw_vis, axis=1)
            if visibility.shape != data["visibility"].shape:
                continue
            data["observation_mask"] = ~((visibility >= .5) & (data["visibility"] < .5))
            data["mask_provenance"] = "recovered_from_matching_raw_rounds"
            return data
        except (OSError, KeyError, ValueError):
            continue
    return data
