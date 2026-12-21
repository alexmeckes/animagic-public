"""Local stand-ins for the GPU stages so the whole pipeline runs on a laptop."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .. import vcache
from ..blender_runner import run_script
from ..config import Settings
from ..rig import load_rig
from ..stages.recon import ReconOutput

NONRIGID_WORDS = ("squash", "stretch", "melt", "jelly", "blob", "wobble", "inflate", "deflate", "morph", "liquid")


class MockBackend:
    name = "mock"

    def __init__(self, settings: Settings):
        self.settings = settings

    def rig(self, mesh: Path, out_dir: Path, *, use_skeleton: bool = False, log_dir: Path | None = None) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "rigged.glb"
        run_script(self.settings, "mock_rig", log_path=(log_dir / "mock_rig.log") if log_dir else None,
                   input=str(mesh), out=str(out))
        return out

    def recon(self, video: Path, mesh: Path, out_dir: Path, *, seed: int, n_frames: int, duration: float,
              concept: str = "", rig_data: Path | None = None, log_dir: Path | None = None) -> ReconOutput:
        out_dir.mkdir(parents=True, exist_ok=True)
        if rig_data is None:
            raise RuntimeError("mock recon needs rig_data")
        nonrigid = any(w in concept.lower() for w in NONRIGID_WORDS)
        if nonrigid:
            return self._nonrigid(rig_data, out_dir, n_frames + 1, duration, seed)
        return self._articulated(mesh, rig_data, out_dir, n_frames + 1, duration, seed, log_dir)

    def track(self, video: Path, queries: Path, out_dir: Path, *, max_width: int = 1280, log_dir: Path | None = None,
              **context) -> Path:
        """Perfect tracks of the mock motion, projected through the saved camera (visibility = 1)."""
        import json

        from ..camera import PinholeCamera
        from ..media import probe

        out_dir.mkdir(parents=True, exist_ok=True)
        q = np.load(queries)
        vert_idx = q["vert_idx"]
        info = probe(self.settings, video)
        T = max(2, info["n_frames"])
        rig_data, mesh = Path(context["rig_data"]), Path(context["mesh"])
        concept = context.get("concept", "")
        if any(w in concept.lower() for w in NONRIGID_WORDS):
            ro = self._nonrigid(rig_data, out_dir, T, info["duration"], context.get("seed", 0))
        else:
            ro = self._articulated(mesh, rig_data, out_dir, T, info["duration"], context.get("seed", 0), log_dir)
        cache = vcache.load(ro.path)
        verts = vcache.to_zup(cache["verts"], cache["up"]).astype(np.float64)
        cam = PinholeCamera.from_blender(json.load(open(context["cameras_json"]))["cameras"][context.get("view", "three_quarter")])
        tracks = np.stack([cam.project(verts[t][vert_idx]) for t in range(verts.shape[0])]).astype(np.float32)
        out = out_dir / "tracks.npz"
        np.savez_compressed(out, tracks=tracks, visibility=np.ones(tracks.shape[:2], np.float32), fps=np.float64(info["fps"]),
                            size=np.array([info["width"], info["height"]]))
        return out

    def _articulated(self, mesh, rig_data, out_dir, T, duration, seed, log_dir) -> ReconOutput:
        fps = (T - 1) / duration
        bvh = out_dir / "mock_motion.bvh"
        run_script(self.settings, "mock_fit", log_path=(log_dir / "mock_fit.log") if log_dir else None,
                   input=str(mesh), out=str(bvh), frames=T, fps=fps, seed=seed, amplitude=18.0)
        baked = out_dir / "mock_bake.npz"
        run_script(self.settings, "apply_bvh", log_path=(log_dir / "mock_apply_bvh.log") if log_dir else None,
                   input=str(mesh), bvh=str(bvh), out=str(out_dir / "mock_animated.glb"), bake_npz=str(baked))
        rig = load_rig(rig_data)
        cache = vcache.load(baked)
        out = out_dir / "mock_recon.npz"
        vcache.save(out, cache["verts"], cache["faces"], fps=fps, up="z", objects=cache["objects"],
                    extra={"basis": rig.verts_world.astype(np.float32)})
        return ReconOutput(kind="cache", path=out, meta={"mock_mode": "articulated"})

    def _nonrigid(self, rig_data, out_dir, T, duration, seed) -> ReconOutput:
        rig = load_rig(rig_data)
        rest = rig.verts_world.astype(np.float64)
        zmin, zmax = rest[:, 2].min(), rest[:, 2].max()
        h = max(zmax - zmin, 1e-6)
        cx, cy = rest[:, 0].mean(), rest[:, 1].mean()
        frames = []
        for t in range(T):
            u = 2 * math.pi * t / max(T - 1, 1)
            s = 1.0 + 0.35 * math.sin(u)              # vertical squash/stretch
            twist = math.radians(35.0) * math.sin(u)  # twist increasing with height
            v = rest.copy()
            zn = (v[:, 2] - zmin) / h
            v[:, 2] = zmin + (v[:, 2] - zmin) * s
            xy = v[:, :2] - [cx, cy]
            xy *= (1.0 / math.sqrt(s))
            ang = twist * zn
            c, sn = np.cos(ang), np.sin(ang)
            xy = np.stack([c * xy[:, 0] - sn * xy[:, 1], sn * xy[:, 0] + c * xy[:, 1]], axis=1)
            v[:, :2] = xy + [cx, cy]
            frames.append(v.astype(np.float32))
        verts = np.stack(frames, 0)
        out = out_dir / "mock_recon.npz"
        vcache.save(out, verts, rig.faces, fps=(T - 1) / duration, up="z", objects=rig.objects,
                    extra={"basis": rig.verts_world.astype(np.float32)})
        return ReconOutput(kind="cache", path=out, meta={"mock_mode": "nonrigid"})
