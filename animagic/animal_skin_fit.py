"""Fit an existing animal SkinTokens rig to a transferred dense animation.

This stage changes joint rotations and root translation only. Its target is an
inferred dense surface, not observed contact or independent 3D ground truth.
Profiles declare anatomy-specific limits and diagnostic regions explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from animagic.rig import RigData, load_rig


AXES = {"x": 0, "y": 1, "z": 2}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _region_mask(rig: RigData, definition: dict | None) -> np.ndarray:
    if definition is None:
        return np.zeros(len(rig.verts_arm), dtype=bool)
    if set(definition) != {"space", "axis", "less_than"}:
        raise ValueError("Region requires space, axis and less_than")
    space = definition["space"]
    axis = definition["axis"]
    if space not in ("arm", "world") or axis not in AXES:
        raise ValueError("Region space must be arm/world and axis x/y/z")
    bound = float(definition["less_than"])
    if not np.isfinite(bound):
        raise ValueError("Region bound must be finite")
    vertices = rig.verts_arm if space == "arm" else rig.verts_world
    return vertices[:, AXES[axis]] < bound


def load_profile(path: Path, rig: RigData) -> dict:
    """Load a profile and reject silently missing or extra SkinTokens bones."""
    profile = json.loads(path.read_text())
    required = {
        "version", "name", "frames", "bone_limits_deg", "sample_seed",
        "uniform_sample_vertices", "extra_sample_region", "diagnostic_region",
        "max_rest_distance", "max_opening_target_distance", "duplicate_rest_radius",
        "max_duplicate_trajectory_gap", "optimizer", "loss",
    }
    missing = required - set(profile)
    if missing:
        raise ValueError(f"Profile missing keys: {sorted(missing)}")
    if profile["version"] != 1:
        raise ValueError("Unsupported animal fit profile version")
    names = set(rig.bone_names)
    if len(names) != rig.n_bones:
        raise ValueError("Rig bone names must be unique")
    limits = profile["bone_limits_deg"]
    if not isinstance(limits, dict):
        raise ValueError("bone_limits_deg must map every bone name to XYZ limits")
    if names != set(limits):
        raise ValueError(f"Bone limits mismatch: missing={sorted(names - set(limits))}, "
                         f"extra={sorted(set(limits) - names)}")
    for name, angles in limits.items():
        if len(angles) != 3 or not np.all(np.isfinite(angles)) or np.any(np.asarray(angles) < 0):
            raise ValueError(f"Invalid XYZ degree limits for {name}")
    if int(profile["uniform_sample_vertices"]) <= 0:
        raise ValueError("uniform_sample_vertices must be positive")
    for key in ("max_rest_distance", "max_opening_target_distance", "duplicate_rest_radius", "max_duplicate_trajectory_gap"):
        if not np.isfinite(profile[key]) or profile[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    for key in ("angle_l2", "root_z_l2", "angle_second_difference", "root_second_difference"):
        if key not in profile["loss"] or not np.isfinite(profile["loss"][key]) or profile["loss"][key] < 0:
            raise ValueError(f"loss.{key} must be nonnegative and finite")
    for key in ("lr", "max_iter", "max_eval", "history_size", "tolerance_grad", "tolerance_change", "torch_threads"):
        if key not in profile["optimizer"] or not np.isfinite(profile["optimizer"][key]) or profile["optimizer"][key] <= 0:
            raise ValueError(f"optimizer.{key} must be positive and finite")
    _region_mask(rig, profile["extra_sample_region"])
    _region_mask(rig, profile["diagnostic_region"])
    return profile


def rest_correspondence(
    rig: RigData, original_vertices: np.ndarray, dense_vertices: np.ndarray, profile: dict,
) -> tuple[np.ndarray, dict]:
    """Map rig rest vertices to source vertices and check coincident seam motion."""
    original_vertices = np.asarray(original_vertices)
    dense_vertices = np.asarray(dense_vertices)
    if original_vertices.ndim != 2 or original_vertices.shape[1] != 3:
        raise ValueError("original vertices must have shape (V,3)")
    if dense_vertices.ndim != 3 or dense_vertices.shape[1:] != original_vertices.shape:
        raise ValueError("dense vertices must have shape (F,V,3) on the original mesh")
    if not np.all(np.isfinite(original_vertices)) or not np.all(np.isfinite(dense_vertices)):
        raise ValueError("Original and dense vertices must be finite")
    tree = cKDTree(original_vertices)
    distance, index = tree.query(rig.verts_world)
    max_distance = float(distance.max())
    if max_distance > profile["max_rest_distance"]:
        raise ValueError(f"Rest correspondence exceeds limit: {max_distance:.6g}")
    # The Blender export duplicates seam vertices. Nearest rest position is safe
    # only when those copies have the same dense trajectory, as in the boar case.
    pairs = np.asarray(list(tree.query_pairs(profile["duplicate_rest_radius"])), dtype=np.int64).reshape(-1, 2)
    gap = 0.0
    if len(pairs):
        gap = float(np.linalg.norm(dense_vertices[:, pairs[:, 0]] - dense_vertices[:, pairs[:, 1]], axis=-1).max())
    if gap > profile["max_duplicate_trajectory_gap"]:
        raise ValueError(f"Coincident source vertices have different trajectories: {gap:.6g}")
    return index, {
        "max_rest_distance": max_distance,
        "mapped_source_vertices": int(len(np.unique(index))),
        "source_vertices": int(len(original_vertices)),
        "coincident_source_pairs": int(len(pairs)),
        "max_coincident_trajectory_gap": gap,
    }


def _frames(frame_spec: str | list[int], total: int) -> np.ndarray:
    if frame_spec == "all":
        frames = np.arange(total, dtype=int)
    elif isinstance(frame_spec, list):
        if not all(type(frame) is int for frame in frame_spec):
            raise ValueError("frames must contain integers")
        frames = np.asarray(frame_spec, dtype=int)
        if frames.ndim != 1 or not np.array_equal(frames, np.unique(frames)):
            raise ValueError("frames must be a sorted unique list")
    else:
        raise ValueError("frames must be 'all' or a sorted list")
    if not len(frames) or frames[0] != 0 or frames[-1] >= total or np.any(frames < 0):
        raise ValueError("frames must start with rest frame 0 and stay within the dense clip")
    if np.any(np.diff(frames) != 1):
        raise ValueError("Reusable export requires consecutive frames at the dense clip FPS")
    return frames


def fit(rig: RigData, target_world: np.ndarray, frames: np.ndarray, profile: dict) -> tuple[dict, dict]:
    """Return compatible motion/evaluation arrays and same-clip fit diagnostics."""
    import torch

    start = time.time()
    if len(rig.parents) != rig.n_bones or np.any(rig.parents >= np.arange(rig.n_bones)):
        raise ValueError("Rig parents must precede their children")
    height = float(np.ptp(rig.verts_world[:, 2]))
    if not np.isfinite(height) or height <= 0:
        raise ValueError("Rig must have positive world-Z height")
    if not np.all(np.isfinite(rig.weights)) or not np.allclose(rig.weights.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Rig skin weights must be finite and normalized")
    if np.any(rig.weights < -1e-8):
        raise ValueError("Rig skin weights must be nonnegative")
    if target_world.shape != (len(frames), len(rig.verts_arm), 3):
        raise ValueError("Target dimensions must match selected frames and rig vertices")
    opening_target_error = float(np.linalg.norm(target_world[0] - rig.verts_world, axis=-1).max())
    if opening_target_error > profile["max_opening_target_distance"]:
        raise ValueError(f"Opening dense target is not the rig rest pose: {opening_target_error:.6g}")
    target = rig.world_to_arm(target_world)
    count, bones = len(frames), rig.n_bones
    rng = np.random.default_rng(int(profile["sample_seed"]))
    sample = rng.choice(len(rig.verts_arm), min(int(profile["uniform_sample_vertices"]), len(rig.verts_arm)), replace=False)
    extra = np.flatnonzero(_region_mask(rig, profile["extra_sample_region"]))
    sample = np.unique(np.r_[sample, extra])
    holdout = np.setdiff1d(np.arange(len(rig.verts_arm)), sample)
    torch.set_num_threads(int(profile["optimizer"]["torch_threads"]))
    dtype = torch.float64
    tensor = lambda v: torch.tensor(v, dtype=dtype)
    heads = tensor(rig.heads)
    point_weights = tensor(rig.weights[sample])
    offsets = point_weights[:, :, None] * (tensor(rig.verts_arm[sample])[:, None] - heads[None])
    truth = tensor(target[:, sample])
    limits = np.deg2rad(np.asarray([profile["bone_limits_deg"][name] for name in rig.bone_names]))
    angle_parameter = torch.nn.Parameter(torch.zeros((count, bones, 3), dtype=dtype))
    root_parameter = torch.nn.Parameter(torch.zeros((count, 3), dtype=dtype))
    frame_mask = tensor(np.r_[0, np.ones(count - 1)])
    limit_tensor = tensor(limits)

    def evaluate():
        angles = torch.tanh(angle_parameter) * limit_tensor * frame_mask[:, None, None]
        a, b, c = angles.unbind(-1)
        cx, sx = a.cos(), a.sin()
        cy, sy = b.cos(), b.sin()
        cz, sz = c.cos(), c.sin()
        zero, one = torch.zeros_like(a), torch.ones_like(a)
        rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).reshape(count, bones, 3, 3)
        ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(count, bones, 3, 3)
        rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).reshape(count, bones, 3, 3)
        local = rz @ ry @ rx
        rotation, position = [], []
        for j, parent in enumerate(rig.parents):
            if parent < 0:
                rotation.append(local[:, j])
                position.append(heads[j] + root_parameter * frame_mask[:, None])
            else:
                rotation.append(rotation[parent] @ local[:, j])
                position.append(position[parent] + torch.einsum("fij,j->fi", rotation[parent], heads[j] - heads[parent]))
        rotation, position = torch.stack(rotation, 1), torch.stack(position, 1)
        predicted = torch.einsum("fbij,vbj->fvi", rotation, offsets) + torch.einsum("vb,fbi->fvi", point_weights, position)
        return angles, rotation, position, predicted

    opt = profile["optimizer"]
    solver = torch.optim.LBFGS(
        [angle_parameter, root_parameter], lr=opt["lr"], max_iter=int(opt["max_iter"]),
        max_eval=int(opt["max_eval"]), history_size=int(opt["history_size"]),
        line_search_fn="strong_wolfe", tolerance_grad=opt["tolerance_grad"],
        tolerance_change=opt["tolerance_change"],
    )
    loss_weights = profile["loss"]
    history = []

    def closure():
        solver.zero_grad()
        angles, _, _, predicted = evaluate()
        fit_loss = (((predicted - truth) / height) ** 2).mean()
        loss = fit_loss + loss_weights["angle_l2"] * (angles ** 2).mean()
        loss = loss + loss_weights["root_z_l2"] * (root_parameter[:, 2] ** 2).mean()
        if count >= 3:
            loss = loss + loss_weights["angle_second_difference"] * ((angles[2:] - 2 * angles[1:-1] + angles[:-2]) ** 2).mean()
            loss = loss + loss_weights["root_second_difference"] * ((root_parameter[2:] - 2 * root_parameter[1:-1] + root_parameter[:-2]) ** 2).mean()
        loss.backward()
        history.append(float(fit_loss.detach()))
        return loss

    solver.step(closure)
    with torch.no_grad():
        angles, rotation, position, _ = evaluate()
        angles, rotation, position = angles.numpy(), rotation.numpy(), position.numpy()
    fitted = np.zeros_like(target)
    for j in range(bones):
        fitted += rig.weights[None, :, j, None] * (
            np.einsum("fij,vj->fvi", rotation[:, j], rig.verts_arm - rig.heads[j]) + position[:, j, None]
        )
    world = rig.arm_to_world(fitted)
    error = np.linalg.norm(world - target_world, axis=-1) / height
    region = _region_mask(rig, profile["diagnostic_region"])
    report = {
        "representation": "Existing SkinTokens rig, fixed skeleton, skin weights and bone lengths; joint rotations and root translation only",
        "target_semantics": "Agreement with transferred inferred dense surfaces from the same source clip; not independent motion truth",
        "contact_status": "not_evaluated",
        "frames": frames.tolist(), "sample_vertices": int(len(sample)),
        "spatial_holdout_vertices": int(len(holdout)), "closure_calls": len(history),
        "surface_rms_over_height": float(np.sqrt((error ** 2).mean())),
        "surface_p95_over_height": float(np.percentile(error, 95)),
        "surface_max_over_height": float(error.max()),
        "sample_p95_over_height": float(np.percentile(error[:, sample], 95)),
        "spatial_holdout_p95_over_height": float(np.percentile(error[:, holdout], 95)) if len(holdout) else None,
        "diagnostic_region_vertices": int(region.sum()),
        "diagnostic_region_p95_over_height": float(np.percentile(error[:, region], 95)) if region.any() else None,
        "opening_max_error": float(np.linalg.norm(world[0] - rig.verts_world, axis=-1).max()),
        "opening_target_max_error": opening_target_error,
        "elapsed_seconds": time.time() - start,
    }
    motion = {"R": rotation, "position": position, "angles": angles,
              "root": root_parameter.detach().numpy(), "frames": frames}
    evaluated = {"vertices": world, "target": target_world, "faces": rig.faces, "frames": frames}
    return {"motion": motion, "evaluated": evaluated}, report


def run(profile_path: Path, rig_path: Path, dense_path: Path, original_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing fit: {output_dir}")
    rig = load_rig(rig_path)
    profile = load_profile(profile_path, rig)
    with np.load(dense_path, allow_pickle=False) as dense, np.load(original_path, allow_pickle=False) as original:
        source = np.asarray(dense["vertices"])
        original_vertices = np.asarray(original["vertices"])
        fps = int(dense["fps"])
    frames = _frames(profile["frames"], len(source))
    index, correspondence = rest_correspondence(rig, original_vertices, source, profile)
    arrays, report = fit(rig, source[frames][:, index], frames, profile)
    report.update({"profile": profile["name"], "fps": fps, "correspondence": correspondence,
                   "source_clip_frames": int(len(source)),
                   "hashes": {str(p): _sha(p) for p in (profile_path, rig_path, dense_path, original_path, Path(__file__))}})
    output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output_dir / "motion.npz", **arrays["motion"], fps=fps)
    np.savez_compressed(output_dir / "evaluated.npz", **arrays["evaluated"], fps=fps)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.profile, args.rig, args.dense, args.original, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
