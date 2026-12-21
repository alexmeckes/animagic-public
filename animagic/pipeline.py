"""Orchestration: prepare a character once, then run any number of animation concepts against it."""
from __future__ import annotations

import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import bvh as bvhlib
from . import vcache
from .backends import get_backend
from .camera import PinholeCamera
from .blender_runner import run_script
from .config import Settings
from .media import resample_to_frames
from .rig import load_rig
from .stages.chain import generate_beats
from .stages.export import export_skeletal, export_vertex_cache
from .stages.fit import anchor_to_rest, build_bvh, fit_skeleton, lbs
from .stages.ik import select_queries, solve_ik
from .stages.track import track_clip, load_tracks
from .stages.recon import concat_caches, output_to_cache
from .stages.router import route as route_decision
from .stages.video import get_provider
from .workspace import Workspace, slugify

VIEWS = ["front", "three_quarter", "side", "side_high", "back"]
START_VIEW = "three_quarter"
LOCOMOTION_WORDS = ("walk", "run", "trot", "gallop", "jog", "sprint", "stroll", "march", "pace", "canter", "prowl",
                    "crawl", "skip", "hop", "bound", "dash", "chase", "wander")
VIEW_PROMPT = {"three_quarter": "three-quarter", "side": "side", "side_high": "slightly elevated side", "front": "front", "back": "rear"}


def choose_view(concept: str, setting: str, locomotion_view: str = "side_high") -> str:
    """Camera for the clip's first frame. Legs swing in the image plane from the side; from slightly above, the far
    legs also show above the near ones instead of hiding behind them."""
    if setting != "auto":
        return setting
    words = re.findall(r"[a-z]+", concept.lower())
    return locomotion_view if any(w.startswith(k) for w in words for k in LOCOMOTION_WORDS) else "three_quarter"


def ensure_projection(settings: Settings, assets: dict, view: str, log_dir: Path | None = None) -> Path:
    """Vertex projection + visibility for a turnaround view (three_quarter is made by prepare; others on demand)."""
    out = Path(assets["rigged"]).parent / f"projection_{view}.npz"
    if not out.exists():
        run_script(settings, "project_vertices", log_path=(log_dir / f"project_{view}.log") if log_dir else None,
                   input=str(assets["rigged"]), cameras=assets["cameras_json"], view=view, out=str(out))
    return out
CONCEPT_STAGES_TRACK = ["video", "track", "reshoot", "recon", "ik", "skeletal", "route", "export", "quality"]
CONCEPT_STAGES_RDMESH = ["video", "recon", "fit", "skeletal", "route", "export", "quality"]


def log(msg: str) -> None:
    print(f"[animagic] {msg}", flush=True)


def _render_size(settings: Settings) -> tuple[int, int]:
    w, h = settings.render_width, settings.render_height
    if settings.aspect == "9:16" and w > h:
        w, h = h, w
    if settings.aspect == "16:9" and h > w:
        w, h = h, w
    return w, h


# ------------------------------------------------------------------ character
def prepare_character(settings: Settings, name: str, mesh: Path, *, use_skeleton: bool = False,
                      keep_rig: bool = False, force: bool = False, backend=None, redo: set[str] | None = None,
                      front: str = "auto") -> dict:
    redo = redo or set()
    ws = Workspace(settings)
    cdir, rig_dir, logs = ws.char_dir(name), ws.rig_dir(name), ws.char_dir(name) / "logs"
    cdir.mkdir(parents=True, exist_ok=True)
    man = ws.char_manifest(name)
    man.meta(name=name, source=str(mesh))
    src = cdir / "source.glb"
    if force or "source" in redo or not man.get("source"):
        man.start("source")
        if mesh.suffix.lower() == ".glb":
            shutil.copy(mesh, src)
        else:
            run_script(settings, "convert_to_glb", log_path=logs / "convert.log", input=str(mesh), out=str(src))
        dec = run_script(settings, "decimate", log_path=logs / "decimate.log", input=str(src),
                         out=str(cdir / "source_decimated.glb"), max_verts=settings.max_verts)
        if dec["decimated"]:
            log(f"decimated {name}: {dec['verts_before']} -> {dec['verts_after']} vertices")
            src = cdir / "source_decimated.glb"
        man.done("source", {"path": str(src), "verts": dec["verts_after"], "verts_original": dec["verts_before"]})
    src = Path(man.get("source")["path"])
    if force or "rig" in redo or not man.get("rig"):
        man.start("rig")
        t0 = time.time()
        try:
            if keep_rig:
                log(f"keeping {name}'s own rig (animations stripped)")
                rig_dir.mkdir(parents=True, exist_ok=True)
                res = run_script(settings, "passthrough_rig", log_path=logs / "passthrough_rig.log",
                                 input=str(src), out=str(rig_dir / "rigged.glb"))
                rigged, backend_name = Path(res["out"]), "passthrough"
            else:
                backend = backend or get_backend(settings)
                log(f"rigging {name} with {backend.name}")
                rigged, backend_name = backend.rig(src, rig_dir, use_skeleton=use_skeleton, log_dir=logs), backend.name
        except Exception as exc:  # noqa: BLE001
            man.fail("rig", str(exc))
            raise
        man.done("rig", {"path": str(rigged), "backend": backend_name, "seconds": round(time.time() - t0, 1)})
    rigged = Path(man.get("rig")["path"])
    if force or "rig_data" in redo or "rig" in redo or not man.get("rig_data"):
        man.start("rig_data")
        res = run_script(settings, "export_rig_data", log_path=logs / "export_rig_data.log",
                         input=str(rigged), out=str(rig_dir / "rig_data.npz"))
        man.done("rig_data", {k: res[k] for k in ("out", "n_verts", "n_faces", "n_bones", "unweighted_verts", "bones")})
    if force or "turnaround" in redo or "rig" in redo or not man.get("turnaround"):
        log("rendering turnaround")
        man.start("turnaround")
        w, h = _render_size(settings)
        res = run_script(settings, "turnaround", log_path=logs / "turnaround.log", input=str(rigged),
                         out=str(rig_dir / "turnaround"), views=",".join(VIEWS), width=w, height=h, front=front,
                         tracking_images=True)
        log(f"facing direction {['%.2f' % v for v in res['front']]} (confidence {res['front_confidence']})")
        man.done("turnaround", {"images": res["images"], "tracking_images": res.get("tracking_images", {}),
                                "tracking_colours": res.get("tracking_colours"), "bbox": res["bbox"],
                                "front": res["front"], "front_confidence": res["front_confidence"], "cameras_json": res["cameras_json"]})
    if force or "projection" in redo or "turnaround" in redo or "rig" in redo or not man.get("projection"):
        man.start("projection")
        ta = man.get("turnaround")
        res = run_script(settings, "project_vertices", log_path=logs / "project_vertices.log", input=str(rigged),
                         cameras=ta["cameras_json"], view=START_VIEW, out=str(rig_dir / f"projection_{START_VIEW}.npz"))
        man.done("projection", {"path": res["out"], "n_visible": res["n_visible"], "n_verts": res["n_verts"],
                                "pinhole_max_pixel_deviation": res["pinhole_max_pixel_deviation"]})
    check_character_rig(settings, name, force=force or 'rig_quality' in redo)
    man = ws.char_manifest(name)
    return man.data


def character_assets(settings: Settings, name: str) -> dict:
    ws = Workspace(settings)
    man = ws.char_manifest(name)
    rig, rig_data, ta, pj = man.get("rig"), man.get("rig_data"), man.get("turnaround"), man.get("projection")
    if not (rig and rig_data and ta and pj):
        raise RuntimeError(f"character '{name}' is not fully prepared; run `animagic prepare {name} <mesh> --redo turnaround`")
    return {"rigged": Path(rig["path"]), "rig_data": Path(rig_data["out"]),
            "images": {k: Path(v) for k, v in ta["images"].items()},
            "tracking_images": {k: Path(v) for k, v in (ta.get("tracking_images") or {}).items()},
            "tracking_colours": Path(ta["tracking_colours"]) if ta.get("tracking_colours") else None, "cameras_json": ta.get("cameras_json"),
            "front": ta.get("front"), "projection": Path(pj["path"])}


def check_character_rig(settings: Settings, name: str, *, force=False):
    """Local qualification, cached only for identical rig bytes and policy."""
    from .stages.rig_quality import qualify
    ws = Workspace(settings)
    man = ws.char_manifest(name)
    rig, data, ta = man.get('rig'), man.get('rig_data'), man.get('turnaround')
    if not (rig and data and ta):
        raise RuntimeError(f"Prepare '{name}' before checking its rig")
    man.start('rig_quality')
    try:
        report = qualify(settings, Path(data['out']), Path(rig['path']), ws.rig_dir(name)/'quality',
                         front=ta.get('front', [0, -1, 0]), force=force, profile=settings.character_profile)
    except Exception as exc:
        man.fail('rig_quality', str(exc))
        raise
    man.done('rig_quality', {'status': report['status'], 'report': report['report'],
                             'artifacts': report['artifacts'], 'failed_checks': report['failed_checks']})
    log(f"rig qualification: {report['status']} ({report['report']})")
    return report


# ------------------------------------------------------------------ concept
def run_concept(settings: Settings, name: str, concept: str, *, beats: list[str] | None = None, seed: int = 0,
                force: bool = False, from_stage: str | None = None, backend=None, provider=None,
                view: str | None = None, motion: str | None = None, playback: str | None = None,
                source_video: Path | None = None) -> dict:
    motion = motion or settings.motion_source
    if motion == 'mocapanything':
        from .mocap_pipeline import run_mocap_concept
        return run_mocap_concept(settings, name, concept, beats=beats, seed=seed, force=force,
                                 from_stage=from_stage, provider=provider, view=view,
                                 playback=playback, source_video=source_video)
    if motion not in ('track', 'rdmesh'):
        raise ValueError(f'Unknown motion route: {motion}')
    if source_video is not None:
        raise ValueError('--source-video currently requires --motion mocapanything')
    if playback not in (None, 'loop', 'one-shot'):
        raise ValueError('playback must be loop or one-shot')
    if playback == 'loop' and beats and len(beats) != 1:
        raise ValueError('A loop requires one steady action; use one-shot for a sequence of beats')
    ws = Workspace(settings)
    assets = character_assets(settings, name)
    rig_quality = check_character_rig(settings, name)
    if rig_quality['status'] != 'passed' and not settings.allow_unqualified_rig:
        raise RuntimeError(f"Rig qualification needs review: {rig_quality['report']}. Repair the rig before generating motion. "
                           "For a deliberate diagnostic run only, use --allow-unqualified-rig.")
    motion = motion or settings.motion_source
    cam_view = choose_view(concept, view or settings.video_view, settings.locomotion_view)
    slug = slugify(concept) + ("" if cam_view == START_VIEW else f"--{cam_view}") + ("--tex" if settings.track_texture else "")
    if playback:
        slug += f'--{playback}'
    cdir = ws.concept_dir(name, slug)
    logs = cdir / "logs"
    cdir.mkdir(parents=True, exist_ok=True)
    man = ws.concept_manifest(name, slug)
    from .stages.motion_quality import sha256
    recovery_files = [Path(__file__).with_name('recovery.py'), Path(__file__).with_name('character_profile.py'), Path(__file__).with_name('reference_motion.py'),
                      Path(__file__).parent/'stages/ik.py', Path(__file__).parent/'stages/refine.py']
    recovery_fingerprint = {str(p): sha256(p) for p in recovery_files}
    recovery_fingerprint['profile'] = sha256(settings.character_profile) if settings.character_profile else None
    recovery_fingerprint['action_prior'] = sha256(settings.action_prior) if settings.action_prior else None
    previous_fingerprint = man.data.get('meta', {}).get('recovery_fingerprint')
    changed_recovery = previous_fingerprint != recovery_fingerprint and any(
        stage in man.data.get('stages', {}) for stage in ('ik', 'skeletal', 'route', 'export'))
    summary_path = cdir / "summary.json"
    if summary_path.exists():
        pending = json.loads(summary_path.read_text())
        pending.update(status="needs_review", export={}, quality={"status": "checking"})
        summary_path.write_text(json.dumps(pending, indent=2))
    beats = beats or [concept]
    man.meta(character=name, concept=concept, beats=beats, seed=seed, slug=slug, motion=motion, view=cam_view, playback=playback,
             rig_qualification={'status': rig_quality['status'], 'report': rig_quality['report'],
                                'diagnostic_override': bool(settings.allow_unqualified_rig and rig_quality['status'] != 'passed')},
             settings={"backend": settings.backend, "video_provider": settings.video_provider,
                       "clip_seconds": settings.clip_seconds, "aspect": settings.aspect, "out_fps": settings.out_fps,
                       "recon_frames": settings.recon_frames, "route_threshold": settings.route_threshold,
                       "route_reproj_threshold": settings.route_reproj_threshold,
                       "character_profile": str(settings.character_profile.resolve()) if settings.character_profile else None,
                       "action_prior": str(settings.action_prior.resolve()) if settings.action_prior else None})
    backend = backend or get_backend(settings)
    provider = provider or get_provider(settings)
    rig = load_rig(assets["rig_data"])
    cameras_json = Path(assets["cameras_json"]) if assets.get("cameras_json") else None
    projection = ensure_projection(settings, assets, cam_view, logs)
    log(f"{slug}: camera view '{cam_view}'")
    stages = CONCEPT_STAGES_TRACK if motion == "track" else CONCEPT_STAGES_RDMESH
    from_idx = stages.index(from_stage) if from_stage else None
    if changed_recovery and motion == 'track':
        from_idx = min(from_idx, stages.index('ik')) if from_idx is not None else stages.index('ik')

    def needs(stage: str) -> bool:
        if force:
            return True
        if from_idx is not None and stage in stages and stages.index(stage) >= from_idx:
            return True
        return man.get(stage) is None

    def run_stage(stage: str, fn):
        if not needs(stage):
            log(f"{slug}: {stage} (cached)")
            return man.get(stage)
        log(f"{slug}: {stage}")
        man.start(stage)
        t0 = time.time()
        try:
            out = fn()
        except Exception as exc:  # noqa: BLE001
            man.fail(stage, f"{type(exc).__name__}: {exc}")
            raise
        out = dict(out)
        out["seconds"] = round(time.time() - t0, 1)
        return man.done(stage, out)

    # 1. concept -> video (one clip per beat, chained)
    def _video():
        # the video only has to be *trackable*, not pretty: with track_texture the first frame is the render whose
        # limbs carry distinct colours and a surface-locked noise pattern (turnaround <view>_tracking.png)
        imgs = assets["images"]
        if settings.track_texture:
            if cam_view not in assets.get("tracking_images", {}):
                raise RuntimeError(f"no tracking render for view '{cam_view}'; run `animagic prepare {name} <mesh> --redo turnaround`")
            imgs = assets["tracking_images"]
            log(f"{slug}: seeding the video model with the tracking-textured render")
        refs = [imgs[v] for v in VIEWS if v in imgs]
        return generate_beats(settings, provider, beats, refs, imgs.get(cam_view), cdir / "video",
                              view=VIEW_PROMPT[cam_view], seed=seed, playback=playback)
    video = run_stage("video", _video)

    # 2a. video -> 4D mesh (R-DMesh), per clip, normalised onto the rig topology at out_fps
    def _recon():
        def one(clip: dict) -> dict:
            i = clip["index"]
            clip_dir = cdir / "recon" / f"clip_{i:02d}"
            clip_dir.mkdir(parents=True, exist_ok=True)
            rs = resample_to_frames(settings, Path(clip["path"]), clip_dir / f"input_{settings.recon_frames}.mp4",
                                    settings.recon_frames)
            out = backend.recon(rs["path"], assets["rigged"], clip_dir, seed=seed + i, n_frames=settings.recon_frames,
                                duration=clip["duration"], concept=clip["beat"], rig_data=assets["rig_data"], log_dir=logs)
            info = output_to_cache(settings, out, rig, clip["duration"], clip_dir / "cache.npz", log_dir=logs)
            info["index"] = i
            return info
        workers = 4 if backend.name == "modal" else 1
        with ThreadPoolExecutor(max_workers=workers) as ex:
            infos = sorted(ex.map(one, video["clips"]), key=lambda d: d["index"])
        cat = concat_caches([Path(i["path"]) for i in infos], cdir / "recon" / "cache.npz")
        return {"clips": infos, **cat}

    # 2b. anchor the 4D mesh to the rest pose (frame 0 is the rest render) and save it as the vertex-cache target
    def _anchored_target(recon_out: dict) -> tuple[Path, dict]:
        cache = vcache.load(recon_out["path"])
        target = vcache.to_zup(cache["verts"], cache["up"])
        stats: dict = {}
        if settings.start_mode == "first_frame":
            target, stats = anchor_to_rest(rig, target, iters=settings.fit_iters)
            log(f"{slug}: anchored 4D mesh to rest (frame-0 drift {stats['frame0_drift_mean']:.3f} of diag)")
        out = cdir / "fit" / "target.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        vcache.save(out, target, rig.faces, fps=cache["fps"], up="z", objects=rig.objects)
        return out, stats

    # 3. motion -> BVH
    if motion == "track":
        # 3a. 2D tracks of known mesh vertices, per clip, chained through the clip boundaries
        def _track():
            proj = np.load(projection)
            char_h = float(np.ptp(PinholeCamera.from_blender(json.load(open(cameras_json))["cameras"][cam_view]).project(rig.verts_world)[:, 1]))
            vert_idx, pixels = select_queries(proj, max_points=settings.track_max_points, seed=seed,
                                              part_of_vertex=rig.weights.argmax(1), parents=rig.parents,
                                              margin_px=settings.seed_margin * char_h)
            log(f"{slug}: seeding {len(vert_idx)} tracks clear of other limbs' silhouettes")
            infos = []
            for clip in video["clips"]:
                i = clip["index"]
                clip_dir = cdir / "track" / f"clip_{i:02d}"
                ctx = dict(log_dir=logs, rig_data=str(assets["rig_data"]), mesh=str(assets["rigged"]),
                           cameras_json=str(cameras_json), view=cam_view, concept=clip["beat"], seed=seed + i)
                info = track_clip(settings, backend, video=Path(clip["path"]), queries0={"pixels": pixels, "vert_idx": vert_idx},
                                  out_dir=clip_dir, rig=rig, rigged_glb=assets["rigged"], cameras_json=cameras_json,
                                  view=cam_view, context=ctx, log=lambda m: log(f"{slug}: {m}"),
                                  colours_json=assets.get("tracking_colours") if settings.track_texture else None)
                info["index"] = i
                infos.append(info)
                # next clip starts where this one ended: keep frame-0 points still visible at the last frame
                z = np.load(info["tracks"])
                first = z["t0"] == 0
                keep = first & (z["visibility"][-1] >= 0.5)
                if keep.sum() >= 50:
                    vert_idx, pixels = z["vert_idx"][keep], z["tracks"][-1][keep]
                else:
                    vert_idx, pixels = z["vert_idx"][first], z["tracks"][-1][first]
            return {"clips": infos}
        track = run_stage("track", _track)

        # Refresh from saved observations even when tracking was cached. This
        # inventories evidence; it does not alter the validated solver policy.
        from .stages.observations import inspect_observations
        observation_reports = [inspect_observations(assets['rig_data'], clip['tracks'],
                               cdir/'observations'/f'clip_{i:02d}.json')
                               for i, clip in enumerate(track['clips'])]
        for report in observation_reports:
            if report['unobserved_subtrees']:
                log(f"{slug}: no accepted tracking evidence in subtrees: "
                    + ', '.join(report['unobserved_subtrees']))

        # 3a'. optional second view: ReCamMaster orbit re-shoot of each clip, tracked with the same vertices
        def _reshoot():
            if not settings.reshoot:
                return {"enabled": False}
            from .stages.multiview import reshoot_view
            params = json.load(open(cameras_json))["cameras"][cam_view]
            infos = []
            for clip, tclip in zip(video["clips"], track["clips"]):
                z = np.load(tclip["tracks"])
                first = z["t0"] == 0
                q = {"pixels": z["tracks"][0][first], "vert_idx": z["vert_idx"][first]}
                d = cdir / "reshoot" / f"clip_{clip['index']:02d}"
                v2 = reshoot_view(settings, backend, video=Path(clip["path"]), prompt=clip["beat"], out_dir=d, source_params=params,
                                  queries=q, angle_deg=settings.reshoot_angle, ramp_frames=settings.reshoot_ramp_frames,
                                  side=settings.reshoot_side, log=lambda m: log(f"{slug}: {m}"))
                np.savez_compressed(d / "view2.npz", tracks=v2["tracks"].astype(np.float32), visibility=v2["visibility"],
                                    vert_idx=v2["vert_idx"])
                infos.append({"index": clip["index"], "video": v2["video"], "view2": str(d / "view2.npz"), "frames": v2["frames"],
                              "visible_fraction": v2["visible_fraction"], "angle_deg": v2["angle_deg"],
                              "ramp_frames": v2["ramp_frames"], "side": v2["side"]})
            return {"enabled": True, "clips": infos}
        reshoot = run_stage("reshoot", _reshoot)

        # 3a''. optional 3D prior: R-DMesh (rectification off) anchored to rest, used only to resolve depth
        prior_target = None
        if settings.motion_prior == "rdmesh":
            recon = run_stage("recon", _recon)
            prior_target, _ = _anchored_target(recon)

        # 3b. reprojection IK -> BVH. All clips are solved as ONE sequence: each clip's tracks become a view over
        #     its own frame range (clip k's first frame is clip k-1's last frame), so smoothness spans the cuts.
        def _ik():
            from .stages.ik import detect_contacts, foot_groups, solve_ik_views
            params = json.load(open(cameras_json))["cameras"][cam_view]
            cam = PinholeCamera.from_blender(params)
            views, fps, offset, contacts = [], None, 0, []
            for ci, clip in enumerate(track["clips"]):
                z = load_tracks(Path(clip["tracks"]))
                if "vert_idx" not in z:  # tracks written before re-seeding existed keep vertex ids in queries.npz
                    z["vert_idx"] = np.load(clip["queries"])["vert_idx"]
                    z["t0"] = np.zeros(len(z["vert_idx"]), int)
                fps = fps or float(z["fps"])
                Tc = z["tracks"].shape[0]
                fm = offset + np.arange(Tc)
                views.append(dict(cams=cam, vert_idx=z["vert_idx"], tracks=z["tracks"].astype(np.float64),
                                  visibility=z["visibility"], frame_map=fm, learn_camera=False,
                                  observation_mask=(z.get("observation_mask", np.ones_like(z["visibility"], dtype=bool))
                                                    if settings.hard_track_rejections else np.ones_like(z["visibility"], dtype=bool))))
                if settings.contact_weight > 0:
                    char_h = float(np.ptp(cam.project(rig.verts_world)[:, 1]))
                    for cg in detect_contacts(rig, foot_groups(rig), z["vert_idx"], z["tracks"].astype(np.float64), z["visibility"], char_h):
                        contacts.append({**cg, "frames": cg["frames"] + offset})
                if reshoot.get("enabled"):
                    from .stages.multiview import two_view_solve  # noqa: F401  (kept for the experimental path)
                    from .stages.reshoot import CROP_H, CROP_W, crop_params, frame_map as fmap81
                    from .stages.multiview import requested_angles
                    rc = reshoot["clips"][ci]
                    z2 = np.load(rc["view2"])
                    cp = crop_params(params)
                    crop = cp["_crop"]
                    cam_crop = cam.cropped(crop["scale"], crop["offset_x"], crop["offset_y"], CROP_W, CROP_H)
                    center = rig.verts_world.mean(0)
                    angles = requested_angles(rc["angle_deg"], rc["ramp_frames"], z2["tracks"].shape[0], 1.0 if rc["side"] == "left" else -1.0)
                    views.append(dict(cams=[cam_crop.orbited(center, np.array([0, 0, 1.0]), float(a)) for a in angles],
                                      vert_idx=z2["vert_idx"], tracks=z2["tracks"].astype(np.float64), visibility=z2["visibility"],
                                      frame_map=offset + fmap81(Tc, z2["tracks"].shape[0]), learn_camera=True, orbit_angles=angles,
                                      center=center, weight=0.3))
                offset += Tc - 1
            T_all = offset + 1
            prior_verts = None
            if prior_target is not None:
                pc = vcache.load(prior_target)
                prior_verts = vcache.to_zup(pc["verts"], pc["up"]).astype(np.float64)[:T_all]
            from .character_profile import load_profile
            profile = load_profile(settings.character_profile, rig)
            common = dict(motion_profile=profile, prior3d=prior_verts, w_prior3d=settings.prior_weight if prior_verts is not None else 0.0,
                          prior3d_depth_only=False, contacts=contacts or None, w_contact=settings.contact_weight,
                          log=lambda m: log(f"{slug}: {m}"))
            from .recovery import recover_views
            common.pop('log', None)
            res, refined, diagnostics = recover_views(rig, views, T_all, fps, cdir/'ik', settings,
                np.asarray(json.load(open(cameras_json)).get('front', [0,-1,0])),
                profile, common, log=lambda m: log(f"{slug}: {m}"), return_details=True)
            route_norm = res.reproj_norm
            res = refined.refined
            if contacts:
                log(f"{slug}: contacts on {len(contacts)} feet, {sum(len(c['frames']) for c in contacts)} foot-frames")
            R_s, t_s = refined.R_world, refined.t_all
            cleanup_stats = refined.cleaned["stats"] if refined.cleaned is not None else None
            if cleanup_stats is not None:
                log(f"{slug}: clean-up: belt {cleanup_stats.get('belt_speed_diag_per_s', 0):.2f} diag/s, foot slide "
                    f"{cleanup_stats.get('slide_before_pct_diag_per_frame', float('nan')):.2f}% -> "
                    f"{cleanup_stats.get('slide_after_lock', cleanup_stats.get('slide_after_root_motion', float('nan'))):.2f}% of diag per frame")
            out = cdir / "fit" / "anim.bvh"
            out.parent.mkdir(parents=True, exist_ok=True)
            cuts = []
            acc = 0
            for clip in track["clips"][:-1]:
                acc += int(np.load(clip["tracks"])["tracks"].shape[0]) - 1
                cuts.append(acc)
            if cuts and settings.cut_smooth_frames > 0:
                from .stages.ik import smooth_around
                R_s, t_s = smooth_around(R_s, t_s, cuts, half_window=settings.cut_smooth_frames)
                log(f"{slug}: eased motion around {len(cuts)} clip seam(s) (+-{settings.cut_smooth_frames} frames)")
            bvhlib.write(build_bvh(rig, R_s, t_s, fps), out)
            per_frame = np.array(res.per_frame_px, dtype=float)
            med = float(np.nanmedian(per_frame)) if np.isfinite(per_frame).any() else res.reproj_px_median
            return {"bvh": str(out), "frames": int(T_all), "fps": fps, "reproj_px_median": med,
                    "char_height_px": res.char_height_px, "reproj_norm": route_norm, "reproj_norm_final": med / res.char_height_px,
                    "clips": len(track["clips"]), "before_cleanup_bvh": str(cdir / "ik" / "refined.bvh"),
                    "prior": settings.motion_prior if prior_verts is not None else "none", "joint_solve": True,
                    "cleanup": cleanup_stats,
                    "view_stats": getattr(res, "view_stats", None),
                    "per_frame_px": [round(float(x), 2) for x in per_frame]}
        fit = run_stage("ik", _ik)
    else:
        recon = run_stage("recon", _recon)

        def _fit():
            target_path, stats = _anchored_target(recon)
            cache = vcache.load(target_path)
            target = vcache.to_zup(cache["verts"], cache["up"])
            res = fit_skeleton(rig, target, cache["fps"], cdir / "fit" / "anim.bvh", iters=settings.fit_iters)
            vcache.save(cdir / "fit" / "fitted.npz", res.fitted_world, rig.faces, fps=cache["fps"], up="z", objects=rig.objects)
            return {"bvh": str(res.bvh_path), "frames": res.n_frames, "fps": res.fps, "residual_mean": res.residual_mean,
                    "residual_p95": res.residual_p95, "residual_max": res.residual_max,
                    "fitted": str(cdir / "fit" / "fitted.npz"), "target": str(target_path), "anchored": bool(stats), **stats}
        fit = run_stage("fit", _fit)

    # 4. apply the BVH in Blender: animated GLB + baked vertices (+ preview from the video's camera)
    def _skeletal():
        return export_skeletal(settings, assets["rigged"], Path(fit["bvh"]), cdir / "skeletal", preview=settings.preview,
                               bake_npz=cdir / "skeletal" / "bake.npz", log_dir=logs, camera_json=cameras_json,
                               camera_view=cam_view, follow_root=settings.cleanup != "none")
    skel = run_stage("skeletal", _skeletal)

    # 5. route
    def _route():
        if motion == "track":
            ok = fit["reproj_norm"] <= settings.route_reproj_threshold
            d = {"mode": "skeletal" if ok else "vertex_cache", "method": "reprojection", "mean": fit["reproj_norm"],
                 "p95": None, "max": None, "threshold": settings.route_reproj_threshold,
                 "reproj_px_median": fit["reproj_px_median"], "char_height_px": fit["char_height_px"]}
        else:
            report = route_decision(rig, vcache.load(fit["target"]), vcache.load(skel["bake_npz"]), settings.route_threshold)
            d = report.to_dict()
            d["fit_residual_mean"] = fit["residual_mean"]
        (cdir / "route.json").write_text(json.dumps(d, indent=2))
        return d
    route = run_stage("route", _route)

    # 6. export the chosen tier (vertex cache needs the 4D mesh: reconstruct on demand on the track path)
    def _export():
        exp = cdir / "export"
        exp.mkdir(parents=True, exist_ok=True)
        for f in exp.iterdir():
            if f.is_file():
                f.unlink()
        if route["mode"] == "skeletal":
            shutil.copy(skel["out"], exp / f"{slug}_skeletal.glb")
            shutil.copy(fit["bvh"], exp / f"{slug}.bvh")
            files = {"glb": str(exp / f"{slug}_skeletal.glb"), "bvh": str(exp / f"{slug}.bvh")}
            if skel.get("preview"):
                shutil.copy(skel["preview"], exp / "preview.mp4")
                files["preview"] = str(exp / "preview.mp4")
        else:
            if motion == "track":
                if prior_target is not None:
                    target_path = prior_target
                else:
                    recon_out = run_stage("recon", _recon)
                    target_path, _ = _anchored_target(recon_out)
            else:
                target_path = Path(fit["target"])
            res = export_vertex_cache(settings, assets["rigged"], Path(target_path), exp, preview=settings.preview,
                                      log_dir=logs, camera_json=cameras_json, camera_view=cam_view)
            files = {"abc": res["abc"]}
            if res.get("glb"):
                files["glb"] = res["glb"]
            if res.get("preview"):
                files["preview"] = res["preview"]
            files["topology"] = res["topology"]
        if video.get("full"):
            files["source_video"] = video["full"]
        return {"mode": route["mode"], "files": files,
                "expected_bake": skel.get("bake_npz") if route["mode"] == "skeletal" else str(target_path),
                "frames": skel.get("frames", fit["frames"]) if route["mode"] == "skeletal" else res["frames"],
                "fps": skel.get("fps", fit["fps"]) if route["mode"] == "skeletal" else res["fps"],
                "first_frame": 0 if route["mode"] == "skeletal" and skel.get("loop") else 1}
    export = run_stage("export", _export)
    man.meta(recovery_fingerprint=recovery_fingerprint)

    # Quality is deliberately not skipped by the stage cache. Inspect the exact
    # chosen artifact under today's policy, including older completed concepts.
    log(f"{slug}: checking final exported motion")
    quality = _check_concept_export(settings, man, cdir, assets["rig_data"], playback)

    summary = {"character": name, "concept": concept, "slug": slug, "dir": str(cdir), "motion": motion, "view": cam_view,
               "mode": route["mode"], "status": quality["status"],
               "playback": {"requested": playback, "validated": _playback_passed(quality)},
               "route": {k: route.get(k) for k in ("mean", "p95", "max", "threshold", "method", "fk_error_mean", "reproj_px_median")},
               "frames": export.get("frames", fit["frames"]), "fps": export.get("fps", fit["fps"]), "clips": len(video["clips"]),
               "candidate_export": export["files"], "export": quality["approved_export"],
               "quality": {"status": quality["status"], "report": quality["report"]}}
    if motion == "rdmesh":
        summary["fit_residual_mean"] = fit["residual_mean"]
        summary["frame0_drift"] = fit.get("frame0_drift_mean")
    else:
        summary['observations'] = observation_reports
    _apply_rig_status(summary, rig_quality)
    _apply_workflow_summary(summary, cdir, assets['rig_data'], assets.get('cameras_json'), settings.character_profile)
    (cdir / "summary.json").write_text(json.dumps(summary, indent=2))
    if backend.name == "runpod" and settings.runpod_auto_stop:
        log("stopping RunPod pod (ANIMAGIC_RUNPOD_AUTO_STOP)")
        backend.stop()
    return summary


def _playback_passed(quality):
    artifacts = quality.get("artifacts", {})
    return bool(artifacts) and all(r.get("checks", {}).get("playback", {}).get("passed", False)
                                   for r in artifacts.values())


def _apply_rig_status(summary, rig_quality):
    summary['rig_qualification'] = {'status': rig_quality['status'], 'report': rig_quality['report']}
    if rig_quality['status'] != 'passed':
        summary.update(status='needs_review', export={})


def _check_concept_export(settings, man, cdir, rig_path, playback):
    from .stages.motion_quality import check_export
    export = man.get("export")
    if not export:
        raise ValueError("Concept has no completed export to inspect")
    fit = man.get("ik") or man.get("fit") or {}
    skel = man.get("skeletal") or {}
    expected = export.get("expected_bake")
    if expected is None and export["mode"] == "skeletal":
        expected = skel.get("bake_npz")
    baseline = fit.get("before_cleanup_bvh")
    if baseline is None and man.get("ik") and (cdir/"ik"/"all_clips.bvh").exists():
        baseline = cdir/"ik"/"all_clips.bvh"
    man.start("quality")
    measurement_profile = getattr(settings, 'measurement_profile', None) or man.data.get('meta', {}).get('measurement_profile')
    if measurement_profile:
        man.meta(measurement_profile=str(Path(measurement_profile).resolve()))
    try:
        quality = check_export(settings, rig_path, export["files"], cdir/"quality",
                               frames=export.get("frames", fit.get("frames")),
                               fps=export.get("fps", fit.get("fps")), playback=playback, expected=expected, baseline=baseline,
                               first_frame=export.get("first_frame", 0 if skel.get("loop") else 1),
                               measurement_profile=measurement_profile)
    except Exception as exc:
        man.fail("quality", str(exc))
        raise
    opening_profile = man.data.get('meta', {}).get('settings', {}).get('mocap', {}).get('opening_pose')
    if opening_profile:
        from .opening_quality import check_exported_opening
        for kind, artifact in quality.get('artifacts', {}).items():
            cache = cdir/'quality'/f'{kind}_subframes.npz'
            target = cdir/'quality'/f'{kind}_opening_reference.json'
            try:
                check = check_exported_opening(rig_path, opening_profile, cache, target,
                    first_frame=export.get('first_frame', 1))
            except (OSError, ValueError, KeyError) as exc:
                check = {'passed': False, 'reason': str(exc), 'report': str(target)}
                target.write_text(json.dumps(check, indent=2)+'\n')
            artifact['checks']['opening_reference_surface'] = check
            if not check['passed']:
                artifact['status'] = 'needs_review'
                artifact['failed_checks'].append('opening_reference_surface')
                quality.update(status='needs_review', approved_export={})
        Path(quality['report']).write_text(json.dumps(quality, indent=2)+'\n')
    man.done("quality", {"status": quality["status"], "report": quality["report"]})
    return quality


def check_concept_motion(settings, concept_dir: Path, *, playback=None):
    """Recheck a saved export locally; never initialize providers or GPU backends."""
    from .workspace import Manifest
    cdir = Path(concept_dir)
    man = Manifest(cdir/"manifest.json")
    name = man.data["meta"]["character"]
    intent = playback or man.data["meta"].get("playback")
    rig_path = Workspace(settings).rig_dir(name)/"rig_data.npz"
    # Revoke any previous approval before starting Blender; interruption cannot
    # leave an older summary claiming the current candidate has passed.
    summary_path = cdir/"summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update(status="needs_review", export={}, quality={"status": "checking"})
    summary_path.write_text(json.dumps(summary, indent=2))
    quality = _check_concept_export(settings, man, cdir, rig_path, intent)
    summary.update(status=quality["status"], export=quality["approved_export"],
                   candidate_export=man.get("export")["files"],
                   playback={"requested": intent, "validated": _playback_passed(quality)},
                   quality={"status": quality["status"], "report": quality["report"]})
    profile = man.data.get('meta', {}).get('settings', {}).get('character_profile')
    if man.data['meta'].get('rig_qualification'):
        check_settings = settings.model_copy(update={'character_profile': Path(profile) if profile else None})
        _apply_rig_status(summary, check_character_rig(check_settings, name))
    _apply_workflow_summary(summary, cdir, rig_path, None, profile)
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def _apply_workflow_summary(summary, cdir, rig_path, cameras=None, profile=None):
    from .workflow import apply_workflow
    from .stages.observations import observation_uncertainties
    paths = [rig_path, cameras, profile]
    quality_path = summary.get('quality', {}).get('report')
    if quality_path and Path(quality_path).is_file():
        paths.append(quality_path)
        quality = json.loads(Path(quality_path).read_text())
        for artifact in quality.get('artifacts', {}).values():
            for check in artifact.get('checks', {}).values():
                if check.get('report'):
                    paths.append(check['report'])
            measurements = artifact.get('measurements', {})
            paths.extend(measurements.get('inputs', {}))
            paths.extend(measurements.get('implementation_hashes', {}))
            paths.extend(c['report'] for c in measurements.get('checks', {}).values() if c.get('report'))
    manifest = Path(cdir)/'manifest.json'
    if manifest.exists():
        metadata = json.loads(manifest.read_text()).get('meta', {})
        if metadata.get('settings', {}).get('action_prior'):
            paths.append(metadata['settings']['action_prior'])
        paths.extend(metadata.get('mocap_evidence', []))
        opening_check = metadata.get('opening_check')
        if opening_check:
            paths.append(opening_check)
            opening = json.loads(Path(opening_check).read_text()) if Path(opening_check).is_file() else {}
            summary['opening_pose_check'] = {'passed': bool(opening.get('passed')), 'report': opening_check}
            if not opening.get('passed'):
                summary.setdefault('quality', {})['status'] = 'needs_review'
                summary.update(status='needs_review', export={})
        config_path = Path(cdir)/'workflow_inputs.json'
        config_path.write_text(json.dumps(metadata, sort_keys=True, indent=2)+'\n')
        paths.append(config_path)
    diagnostic = Path(cdir)/'ik'/'motion_diagnostics.json'
    if diagnostic.exists(): paths.append(diagnostic)
    observations = []
    for ref in summary.get('observations', []):
        path = Path(ref['report'])
        if path.exists(): observations.append(json.loads(path.read_text()))
    summary['uncertainties'] = observation_uncertainties(observations, profile)
    summary['uncertainties'].extend(summary.get('mocap_uncertainties', []))
    # Pin source motion and camera/track files even on the local recheck route.
    for ref in observations:
        paths += [v['path'] for v in ref.get('inputs', {}).values()]
    if cameras is None:
        name = summary.get('character')
        if name:
            candidate = Path(rig_path).parent/'turnaround'/'cameras.json'
            if candidate.exists(): paths.append(candidate)
    apply_workflow(summary, cdir, [p for p in paths if p])
