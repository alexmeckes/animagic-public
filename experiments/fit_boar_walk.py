"""Bounded joint-only fit of transferred boar motion onto its SkinTokens rig."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig

CASE = ROOT / "experiments/out/boar_walk"
PROBE = "--probe" in sys.argv
OUT = CASE / ("fit-probe" if PROBE else "fit")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    start = time.time()
    rig = load_rig(CASE / "skintokens/rig-data.npz")
    dense = np.load(CASE / "dense/candidate.npz")
    original = np.load(CASE / "original-mesh.npz")
    distance, index = cKDTree(original["vertices"]).query(rig.verts_world)
    assert distance.max() < 1e-5
    frames = np.array([0, 5, 10, 15, 20, 30] if PROBE else list(range(31)))
    target_world = dense["vertices"][frames][:, index]
    target = rig.world_to_arm(target_world)
    count = len(frames)
    bones = rig.n_bones
    height = float(np.ptp(rig.verts_world[:, 2]))
    rng = np.random.default_rng(20260922)
    sample = rng.choice(len(rig.verts_arm), min(900, len(rig.verts_arm)), replace=False)
    # Always include the distal geometry that a uniform sample might underweight.
    distal = np.flatnonzero(rig.verts_arm[:, 2] < .13)
    sample = np.unique(np.r_[sample, distal])
    torch.set_num_threads(4)
    dtype = torch.float64
    tensor = lambda v: torch.tensor(v, dtype=dtype)
    heads = tensor(rig.heads)
    point_weights = tensor(rig.weights[sample])
    offsets = point_weights[:, :, None] * (tensor(rig.verts_arm[sample])[:, None] - heads[None])
    truth = tensor(target[:, sample])
    # Fit a straight walk without giving every joint unrestricted rotation.
    limits = np.full((bones, 3), np.deg2rad(12.))
    limits[0] = np.deg2rad([7, 7, 7])
    for idx, name in enumerate(rig.bone_names):
        number = int(name.split("_")[-1])
        if number in set(range(7, 23)):
            limits[idx] = np.deg2rad([45, 22, 24])
        elif number in set(range(23, 28)):
            limits[idx] = np.deg2rad([20, 20, 20])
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

    solver = torch.optim.LBFGS([angle_parameter, root_parameter], lr=.75, max_iter=160,
                               max_eval=210, history_size=20, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-9, tolerance_change=1e-11)
    history = []

    def closure():
        solver.zero_grad()
        angles, _, _, predicted = evaluate()
        fit = (((predicted - truth) / height) ** 2).mean()
        loss = fit + .00002 * (angles ** 2).mean() + .002 * (root_parameter[:, 2] ** 2).mean()
        if not PROBE:
            loss = loss + .0002 * ((angles[2:] - 2 * angles[1:-1] + angles[:-2]) ** 2).mean()
            loss = loss + .004 * ((root_parameter[2:] - 2 * root_parameter[1:-1] + root_parameter[:-2]) ** 2).mean()
        loss.backward()
        history.append(float(fit.detach()))
        if len(history) % 40 == 0:
            print("fit", len(history), "rms/height", history[-1] ** .5, flush=True)
        return loss

    solver.step(closure)
    with torch.no_grad():
        angles, rotation, position, _ = evaluate()
        angles, rotation, position = angles.numpy(), rotation.numpy(), position.numpy()
    fitted = np.zeros_like(target)
    for j in range(bones):
        fitted += rig.weights[None, :, j, None] * (
            np.einsum("fij,vj->fvi", rotation[:, j], rig.verts_arm - rig.heads[j]) + position[:, j, None])
    world = rig.arm_to_world(fitted)
    error = np.linalg.norm(world - target_world, axis=-1) / height
    mask = rig.verts_world[:, 2] < .13
    foot_error = np.linalg.norm(world[:, mask] - target_world[:, mask], axis=-1) / height
    report = {
        "representation": "Original SkinTokens boar mesh; fixed skeleton, weights and bone lengths; animated joint rotations and root translation only",
        "frames": frames.tolist(), "fps": 6, "sample_vertices": len(sample), "closure_calls": len(history),
        "surface_rms_over_height": float(np.sqrt((error ** 2).mean())),
        "surface_p95_over_height": float(np.percentile(error, 95)),
        "surface_max_over_height": float(error.max()),
        "distal_p95_over_height": float(np.percentile(foot_error, 95)),
        "opening_max_error": float(np.linalg.norm(world[0] - rig.verts_world, axis=-1).max()),
        "elapsed_seconds": time.time() - start,
        "limits": "Targets are inferred dense surfaces, not independent 3D truth. Motion fit does not establish contacts, loop quality or skin acceptability.",
        "hashes": {str(p.relative_to(ROOT)): sha(p) for p in [CASE / "dense/candidate.npz", CASE / "skintokens/rig-data.npz", Path(__file__)]},
    }
    np.savez_compressed(OUT / "motion.npz", R=rotation, position=position, angles=angles, root=root_parameter.detach().numpy(), frames=frames, fps=6)
    np.savez_compressed(OUT / "evaluated.npz", vertices=world, target=target_world, faces=rig.faces, frames=frames, fps=6)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ["hashes", "limits"]}, indent=2))


if __name__ == "__main__":
    main()
