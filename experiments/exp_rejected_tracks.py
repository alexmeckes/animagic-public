"""Local A/B: exclude explicitly rejected matches, retaining weak occlusion guidance.

Uses saved tracker outputs and ground truth only; never calls a remote backend.
Run from the repo root: .venv/bin/python experiments/exp_rejected_tracks.py
"""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic import vcache
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.cleanup import gait_phase, motion_vertices
from animagic.stages.ik import hinge_axes_from_motion, pass2_inputs, solve_ik_views
from animagic.validate import _score


def recover_rejections(track_dir):
    """Separate tracker invisibility from later colour/deduplication rejection."""
    z = dict(np.load(track_dir / "tracks.npz"))
    chunks, ids, positions = [], [], []
    for q in sorted(track_dir.glob("queries_r*.npz"), key=lambda p: int(p.stem.split("_r")[1])):
        r = int(q.stem.split("_r")[1])
        folder = track_dir / f"r{r}_crop"
        if not (folder / "tracks.npz").exists():
            folder = track_dir / f"r{r}"
        raw = np.load(folder / "tracks.npz")
        chunks.append(raw["visibility"])
        positions.append(raw["tracks"])
        ids.append(np.load(q)["vert_idx"])
    if not np.array_equal(np.concatenate(ids), z["vert_idx"]):
        raise ValueError(f"Cached query order differs: {track_dir}")
    # These benchmark clips use render-sized video, so coordinates must match.
    if not np.allclose(np.concatenate(positions, axis=1), z["tracks"], atol=1e-3):
        raise ValueError(f"Cached track coordinates differ: {track_dir}")
    raw_vis = np.concatenate(chunks, axis=1)
    rejected = (raw_vis >= 0.5) & (z["visibility"] < 0.5)
    visible = z["visibility"] >= 0.5
    total_weight = visible.sum() + 0.3 * (~visible).sum()
    stats = {"frames": int(rejected.shape[0]), "points": int(rejected.shape[1]),
             "rejected_observations": int(rejected.sum()), "rejected_fraction": float(rejected.mean()),
             "rejected_firstpass_weight_fraction": float(0.3 * rejected.sum() / total_weight)}
    return z, rejected, stats


def main():
    root = Path("runs/fox")
    out = Path("experiments/out/rejected_tracks")
    out.mkdir(parents=True, exist_ok=True)
    rig = load_rig(root / "rig/rig_data.npz")
    cameras = json.loads((root / "rig/turnaround/cameras.json").read_text())
    cam = PinholeCamera.from_blender(cameras["cameras"]["side_high"])
    front = np.asarray(cameras["front"])
    results = {"iters": 300, "cleanup": False, "cases": {}}
    for action in ("walk", "run"):
        src = root / f"validate/{action}_side_high_tracking_v2"
        z, rejected, stats = recover_rejections(src / "track")
        cache = vcache.load(src / "gt_verts.npz")
        gtv = vcache.to_zup(cache["verts"], cache["up"]).astype(np.float64)
        truth = np.load(src / "gt_rotations.npz")
        if json.loads(str(truth["bone_names"])) != rig.bone_names:
            raise ValueError("Ground-truth bone order differs")
        T, fps = len(gtv), float(cache["fps"])
        case = {"audit": stats, "truth_phase": gait_phase(rig, gtv, front), "variants": {}}
        for masked in (False, True):
            name = "reject_zero" if masked else "baseline"
            v = dict(cams=cam, vert_idx=z["vert_idx"], tracks=z["tracks"].astype(np.float64),
                     visibility=z["visibility"].copy(), frame_map=np.arange(T), learn_camera=False)
            if masked:
                v["observation_mask"] = ~rejected
            scores = {}
            res = None
            for step in (1, 2):
                kw = {}
                if step == 2:
                    pass2_inputs(rig, [v], res, weights="global", reassign=False)
                    kw = dict(hinge_axes=hinge_axes_from_motion(res.R_world, rig.parents), w_hinge=2.0)
                res = solve_ik_views(rig, [v], T, fps, out / f"{action}_{name}_pass{step}.bvh", iters=300, **kw)
                score = _score(rig, res.R_world, res.t_root, truth["R"], gtv, rig.weights.sum(0) > 1e-6)
                score["phase"] = gait_phase(rig, motion_vertices(rig, res.R_world, res.t_root), front)
                scores[f"pass{step}"] = score
                print(f"{action} {name} pass {step}: vertex={score['vertex_err']*100:.3f}% rot={score['rot_err_deg_mean']:.2f}deg", flush=True)
            case["variants"][name] = scores
        results["cases"][action] = case
        (out / "results.json").write_text(json.dumps(results, indent=2))
    print(out / "results.json", flush=True)


if __name__ == "__main__":
    main()
