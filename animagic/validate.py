"""Score motion recovery against ground truth using an asset's own animation clip.

Renders the clip from one of the character's saved cameras, tracks it with CoTracker on the GPU backend, solves
the IK, and compares recovered bone rotations and vertices with the true ones. Optionally does the same through
R-DMesh for comparison. Render (``texture``, ``speed``) and tracker (``settings.track_crop``) variants let the
"make the video easier to track" ideas be measured before they touch a generated clip. With ``reuse`` (default)
an existing ground-truth render and its tracks are reused, so solver variants are cheap to sweep.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import vcache
from .backends import get_backend
from .blender_runner import run_script
from .camera import PinholeCamera
from .config import Settings
from .pipeline import START_VIEW, character_assets, log
from .rig import load_rig
from .stages.fit import lbs, part_rigidity
from .stages.ik import select_queries, solve_ik
from .workspace import Workspace


def _score(rig, R_world, t_all, R_gt, gtv, active):
    T = min(len(R_world), len(R_gt))
    ang = np.array([[Rotation.from_matrix(R_gt[t, b].T @ R_world[t, b]).magnitude() * 180 / np.pi for b in range(rig.n_bones)]
                    for t in range(T)])
    frames = range(0, T, 4)
    per_vertex = np.mean([np.linalg.norm(rig.arm_to_world(lbs(rig.verts_arm, rig.weights, rig.heads, R_world[t], t_all[t])) - gtv[t],
                                         axis=1) / rig.diag for t in frames], axis=0)
    part = rig.weights.argmax(1)
    by_bone_v = {rig.bone_names[b]: float(per_vertex[part == b].mean()) for b in range(rig.n_bones) if (part == b).any()}
    by_bone_r = {rig.bone_names[b]: float(ang[:, b].mean()) for b in range(rig.n_bones) if active[b]}
    return {"rot_err_deg_mean": float(ang[:, active].mean()), "rot_err_deg_p95": float(np.percentile(ang[:, active], 95)),
            "vertex_err": float(per_vertex.mean()), "rot_err_by_bone": by_bone_r, "vertex_err_by_bone": by_bone_v}


def _tracker_stats(rig, z, perfect, char_h, jump_norm: float = 0.03) -> dict:
    """How good are the tracks themselves (frame-0 points only, whose true pixels we know exactly)?"""
    first = z["t0"] == 0
    d = np.linalg.norm(z["tracks"][:, first] - perfect, axis=2)
    m = z["visibility"][:, first] >= 0.5
    part = rig.weights.argmax(1)[z["vert_idx"][first]]
    by_bone = {}
    for b in np.unique(part):
        sel = part == b
        mb = m[:, sel]
        if mb.any():
            by_bone[rig.bone_names[b]] = {"median_px": float(np.median(d[:, sel][mb])), "visible_fraction": float(mb.mean()),
                                         "jump_fraction": float((d[:, sel][mb] > jump_norm * char_h).mean())}
    return {"median_px": float(np.median(d[m])), "p90_px": float(np.percentile(d[m], 90)), "visible_fraction": float(m.mean()),
            "jump_fraction": float((d[m] > jump_norm * char_h).mean()), "char_height_px": char_h, "by_bone": by_bone}


def validate(settings: Settings, name: str, action: str, *, seconds: float = 4.0, with_rdmesh: bool = False,
             with_reshoot: bool = False, backend=None, view: str = START_VIEW, texture: str = "none", speed: float = 1.0,
             zoom: float = 1.0, reuse: bool = True, tag: str | None = None) -> dict:
    ws = Workspace(settings)
    assets = character_assets(settings, name)
    src = ws.char_dir(name) / "source.glb"
    sub = action.lower() + ("" if view == START_VIEW else f"_{view}") + ("" if texture == "none" else f"_{texture}") \
        + ("" if abs(speed - 1.0) < 1e-6 else f"_x{speed:g}") + ("" if abs(zoom - 1.0) < 1e-6 else f"_z{zoom:g}") \
        + (f"_{tag}" if tag else "")
    out = ws.char_dir(name) / "validate" / sub
    out.mkdir(parents=True, exist_ok=True)
    rig = load_rig(assets["rig_data"])
    gt_json = out / "gt.json"
    if reuse and gt_json.exists() and (out / "gt_verts.npz").exists():
        r = json.loads(gt_json.read_text())
        log(f"reusing ground-truth render in {out}")
    else:
        log(f"rendering ground truth '{action}' for {name} ({view}, texture={texture}, speed={speed:g})")
        r = run_script(settings, "render_gt_animation", input=str(src), action=action, cameras=assets["cameras_json"],
                       view=view, out_dir=str(out), seconds=seconds, fps=settings.out_fps, texture=texture, speed=speed, zoom=zoom)
        gt_json.write_text(json.dumps(r, indent=2, default=str))
    cameras_json = Path(assets["cameras_json"])
    if abs(zoom - 1.0) > 1e-6:  # the zoomed camera replaces the saved one for everything downstream (queries, re-seeding)
        cj = json.load(open(cameras_json))
        cj["cameras"][view] = r["camera"]
        cameras_json = out / "cameras.json"
        cameras_json.write_text(json.dumps(cj, indent=2))
    gt = vcache.load(out / "gt_verts.npz")
    gtv = vcache.to_zup(gt["verts"], gt["up"]).astype(np.float64)
    from .ground_truth import align_vertices
    source_rig_path = out / "gt_rig_data.npz"
    if not reuse or not source_rig_path.exists():
        run_script(settings, "export_rig_data", input=str(src), out=str(source_rig_path))
    gtv, correspondence = align_vertices(rig, load_rig(source_rig_path), gtv)
    gr = np.load(out / "gt_rotations.npz")
    R_gt = gr["R"]
    if json.loads(str(gr["bone_names"])) != rig.bone_names:
        raise RuntimeError("bone order differs between the animated source and the prepared rig")
    cam = PinholeCamera.from_blender(json.load(open(cameras_json))["cameras"][view])
    front = np.asarray(json.load(open(cameras_json)).get("front", [0, -1, 0]), dtype=np.float64)
    char_h0 = float(np.ptp(cam.project(rig.verts_world)[:, 1])) or 1.0
    track_info = out / "track" / "info.json"
    tracks_path = out / "track" / "tracks.npz"
    if reuse and track_info.exists() and tracks_path.exists():
        # Keep the exact query domain of cached tracks, including older rest-pose-seeded runs.
        cached_tracks = np.load(tracks_path)
        idx = cached_tracks["vert_idx"][cached_tracks["t0"] == 0]
        seed_method = json.loads(track_info.read_text()).get("seed_method", "legacy_cached")
    else:
        # Native clips can start far from the rest pose (e.g. arms down instead of T-pose).
        # Determine visibility and safe query locations on the actual first animated frame.
        seed_cache = out / "gt_seed_cache.npz"
        vcache.save(seed_cache, gtv[:1], rig.faces, fps=float(gt["fps"]), up="z")
        seed_projection = out / "gt_seed_projection.npz"
        run_script(settings, "project_vertices", cache=str(seed_cache), cameras=str(cameras_json),
                   view=view, out=str(seed_projection), frames="1")
        proj = np.load(seed_projection)
        idx, _ = select_queries(proj, max_points=settings.track_max_points, part_of_vertex=rig.weights.argmax(1),
                                parents=rig.parents, margin_px=settings.seed_margin * char_h0)
        seed_method = "animated_first_frame"
    colours_json = None
    if texture.startswith("tracking") and (r.get("texture_info") or {}).get("colours"):
        colours_json = out / "tracking_colours.json"
        colours_json.write_text(json.dumps(r["texture_info"]["colours"], indent=1))
    active = rig.weights.sum(0) > 1e-6
    T = gtv.shape[0]
    fps = float(gt["fps"])
    # queries on the surface at the clip's first frame (a real concept clip starts at the rest pose, this one may not)
    q0 = np.stack([cam.project(gtv[0][idx])])[0]
    query_path = out / "queries.npz"
    same_queries = False
    if query_path.exists():
        old_queries = np.load(query_path)
        same_queries = (np.array_equal(old_queries["vert_idx"], idx)
                        and np.allclose(old_queries["pixels"], q0, atol=1e-4, rtol=0))
    np.savez(out / "queries.npz", pixels=q0.astype(np.float32), vert_idx=idx)
    perfect = np.stack([cam.project(gtv[t][idx]) for t in range(T)])
    results = {"character": name, "action": r["action"], "view": view, "texture": texture, "speed": r.get("speed", 1.0), "zoom": zoom,
               "vertex_correspondence": correspondence,
               "frames": T, "gt_motion_per_frame": float(np.linalg.norm(gtv[1:] - gtv[:-1], axis=2).mean() / rig.diag),
               "solver": {"two_pass": settings.two_pass, "pass2_weights": settings.pass2_weights,
                          "pass2_reassign": settings.pass2_reassign, "track_crop": settings.track_crop,
                          "seed_method": seed_method}}
    kw = dict(w_twist=1.0, w_floor=50.0, w_depth=5.0, smooth_order=2, vis_floor=0.3)
    perfect_json = out / "perfect.json"
    if reuse and same_queries and perfect_json.exists():
        results["ik_perfect_tracks"] = json.loads(perfect_json.read_text())
        char_h = results["ik_perfect_tracks"]["char_height_px"]
    else:
        res = solve_ik(rig, cam, idx, perfect, np.ones((T, len(idx))), fps, out / "ik_perfect.bvh", iters=settings.ik_iters, **kw)
        results["ik_perfect_tracks"] = {**_score(rig, res.R_world, res.t_root, R_gt, gtv, active),
                                        "reproj_px_median": res.reproj_px_median, "char_height_px": res.char_height_px}
        perfect_json.write_text(json.dumps(results["ik_perfect_tracks"], indent=2))
        char_h = res.char_height_px
    backend = backend or get_backend(settings)
    from .stages.track import track_clip, load_tracks
    if reuse and track_info.exists() and (out / "track" / "tracks.npz").exists():
        info = json.loads(track_info.read_text())
        log("reusing tracks")
    else:
        log("tracking the ground-truth video")
        ctx = dict(rig_data=str(assets["rig_data"]), mesh=str(assets["rigged"]), cameras_json=str(cameras_json),
                   view=view, concept=action, seed=0)
        info = track_clip(settings, backend, video=Path(r["video"]), queries0={"pixels": q0, "vert_idx": idx}, out_dir=out / "track",
                          rig=rig, rigged_glb=assets["rigged"], cameras_json=cameras_json, view=view,
                          context=ctx, log=log, colours_json=colours_json)
        info["seed_method"] = seed_method
        track_info.write_text(json.dumps(info, indent=2, default=str))
    z = load_tracks(Path(info["tracks"]))
    results["tracker"] = {**_tracker_stats(rig, z, perfect, char_h), "points_total": info["n_points"],
                          "reseed_rounds": info["rounds"], "crop": info.get("crop")}
    from .stages.ik import solve_ik_views
    from .stages.refine import refine_and_cleanup
    v1 = dict(cams=cam, vert_idx=z["vert_idx"], tracks=z["tracks"].astype(np.float64), visibility=z["visibility"].copy(),
              frame_map=np.arange(T), learn_camera=False)
    v1["observation_mask"] = (z.get("observation_mask", np.ones_like(z["visibility"], dtype=bool))
                              if settings.hard_track_rejections else np.ones_like(z["visibility"], dtype=bool))
    res_r = solve_ik_views(rig, [v1], T, fps, out / "ik_pass1.bvh", iters=settings.ik_iters)
    first_pass_result = res_r
    results["ik_tracked_pass1"] = {"vertex_err": _score(rig, res_r.R_world, res_r.t_root, R_gt, gtv, active)["vertex_err"],
                                   "reproj_px_median": res_r.reproj_px_median}
    refined = refine_and_cleanup(rig, [v1], res_r, settings=settings, T=T, fps=fps,
                                 out_bvh=out / "ik_tracked.bvh", cleanup_bvh=out / "ik_cleanup.bvh",
                                 front=front, log=log)
    res_r = refined.refined
    if not settings.two_pass:
        shutil.copyfile(out / "ik_pass1.bvh", out / "ik_tracked.bvh")
    results["solver"]["cleanup_hinge_axes"] = "first_pass" if settings.two_pass else "none"
    results["ik_tracked"] = {**_score(rig, res_r.R_world, res_r.t_root, R_gt, gtv, active), "reproj_px_median": res_r.reproj_px_median,
                             "reproj_norm": res_r.reproj_norm}
    # gait structure: left/right phase of the feet (a walk alternates: -1; a hop moves them together: +1)
    from .stages.cleanup import gait_phase, motion_vertices
    results["gait"] = {"ground_truth": gait_phase(rig, gtv, front),
                       "ik_tracked_pass1": gait_phase(rig, motion_vertices(rig, first_pass_result.R_world, first_pass_result.t_root), front),
                       "ik_tracked": gait_phase(rig, motion_vertices(rig, res_r.R_world, res_r.t_root), front)}
    if refined.cleaned is not None:
        cl = refined.cleaned
        t_no_offset = cl["t_all"] - cl["offset"][:, None, :]   # the clip is an in-place cycle: score without the root motion
        results["ik_cleaned"] = {**_score(rig, cl["R_world"], t_no_offset, R_gt, gtv, active), "cleanup": cl["stats"]}
        results["gait"]["ik_cleaned"] = gait_phase(rig, motion_vertices(rig, cl["R_world"], t_no_offset), front)
    if with_reshoot:
        from .stages.multiview import reshoot_view, two_view_solve
        params = json.load(open(cameras_json))["cameras"][view]
        log("re-shooting the ground-truth video for a second view")
        v2 = reshoot_view(settings, backend, video=Path(r["video"]), prompt=f"{name} {action.lower()} animation, plain gray background, static shot",
                          out_dir=out / "reshoot", source_params=params, queries={"pixels": q0, "vert_idx": idx},
                          angle_deg=settings.reshoot_angle, ramp_frames=settings.reshoot_ramp_frames, side=settings.reshoot_side, log=log)
        view1 = {"vert_idx": z["vert_idx"], "tracks": z["tracks"].astype(np.float64), "visibility": z["visibility"]}
        res2 = two_view_solve(rig, params, view1, v2, T, fps, out / "ik_two_view.bvh", iters=settings.ik_iters)
        results["two_view"] = {**_score(rig, res2.R_world, res2.t_root, R_gt, gtv, active), "view_stats": res2.view_stats,
                               "reshoot_visible_fraction": v2["visible_fraction"], "reshoot_video": v2["video"]}
    if with_rdmesh:
        from .media import resample_to_frames
        from .stages.fit import fit_skeleton
        from .stages.recon import output_to_cache
        from . import bvh as bvhlib
        log("R-DMesh on the ground-truth video (comparison)")
        rd = out / "rdmesh"
        rs = resample_to_frames(settings, Path(r["video"]), rd / "input_64.mp4", settings.recon_frames)
        ro = backend.recon(rs["path"], assets["rigged"], rd, seed=1, n_frames=settings.recon_frames, duration=rs["duration"],
                           rig_data=str(assets["rig_data"]), concept=action)
        output_to_cache(settings, ro, rig, rs["duration"], rd / "cache.npz")
        c = vcache.load(rd / "cache.npz")
        rv = vcache.to_zup(c["verts"], c["up"]).astype(np.float64)[:T]
        fit = fit_skeleton(rig, rv, fps, rd / "fit.bvh", iters=settings.fit_iters)
        b = bvhlib.load(rd / "fit.bvh")
        _, Rw = bvhlib.forward_kinematics(b)
        rj = b.real_joints()
        R_fit = np.stack([np.stack([Rw[t, rj[k]] for k in range(rig.n_bones)]) for t in range(len(rv))])
        results["rdmesh"] = {"vertex_err_4d_mesh": float(np.mean([np.linalg.norm(rv[t] - gtv[t], axis=1).mean() / rig.diag for t in range(0, len(rv), 4)])),
                             "motion_ratio": float((np.linalg.norm(rv[1:] - rv[:-1], axis=2).mean() / rig.diag) / results["gt_motion_per_frame"]),
                             "part_rigidity": float(part_rigidity(rig, rv).mean()),
                             **{k: v for k, v in _score(rig, R_fit, np.zeros((len(rv), rig.n_bones, 3)), R_gt, gtv, active).items()
                                if k not in ("vertex_err", "vertex_err_by_bone", "rot_err_by_bone")}}
    (out / "validation.json").write_text(json.dumps(results, indent=2))
    return results
