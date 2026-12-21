"""One bounded joint-only floor-support trial on the frozen boar walk.

This intentionally does not impose fixed-world hoof locks: the source is an
in-place walk and its floor/belt motion is not calibrated. Source-visible stance
intervals below are human-reviewed hypotheses, not tracked ground truth.
"""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig

CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "contact-fit-followup"
STANCES = {
    # The source camera sees the +X legs best. No calibrated ground plane exists.
    "front_left": {"intervals": [[0, 3], [11, 17], [21, 27]], "confidence": 0.70,
                   "evidence": "Near front dark hoof approaches and tracks the floor/shadow in the source contact sheets; exact touchdown is ambiguous."},
    "hind_left": {"intervals": [[0, 4], [8, 12], [17, 24], [28, 30]], "confidence": 0.65,
                  "evidence": "Near rear hoof's low phases in the source contact sheets; portions overlap body silhouette."},
    "front_right": {"intervals": [[0, 3], [7, 13], [16, 23], [26, 30]], "confidence": 0.35,
                    "evidence": "Far front hoof is intermittently occluded; phases mainly inferred from the recovered rig."},
    "hind_right": {"intervals": [[0, 9], [13, 19], [23, 29]], "confidence": 0.30,
                   "evidence": "Far rear hoof is often occluded; phases mainly inferred from the recovered rig."},
}
FOOT_QUADRANTS = {
    "front_left": (1, -1), "front_right": (-1, -1),
    "hind_left": (1, 1), "hind_right": (-1, 1),
}
LEG_BONES = [4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
# The visible near-hind dense target is itself 0.0276 below the rest-mesh floor.
# Its source image has no calibrated plane, so down-weight only this contradictory
# prior. The annotation confidence remains unchanged as a visibility judgment.
FLOOR_PRIOR_WEIGHT = {"hind_left": 0.25}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edge_metrics(vertices, rig):
    faces = rig.faces
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    rest = np.linalg.norm(rig.verts_world[edges[:, 0]] - rig.verts_world[edges[:, 1]], axis=1)
    keep = rest > 1e-7
    edges, rest = edges[keep], rest[keep]
    mid = (rig.verts_world[edges[:, 0]] + rig.verts_world[edges[:, 1]]) / 2
    rear_ankle = (mid[:, 1] > .12) & (np.abs(mid[:, 0]) > .03) & (mid[:, 2] > .04) & (mid[:, 2] < .23)
    ratio = np.linalg.norm(vertices[:, edges[:, 0]] - vertices[:, edges[:, 1]], axis=-1) / rest
    return {
        "global_p01_p99": np.percentile(ratio, [1, 99]).tolist(),
        "global_max": float(ratio.max()),
        "rear_ankle_edges": int(rear_ankle.sum()),
        "rear_ankle_p01_p99": np.percentile(ratio[:, rear_ankle], [1, 99]).tolist(),
        "rear_ankle_max": float(ratio[:, rear_ankle].max()),
    }


def metrics(vertices, baseline, truth, rig, masks, belt_per_frame):
    height = float(np.ptp(rig.verts_world[:, 2]))
    error = np.linalg.norm(vertices - truth, axis=-1) / height
    base_error = np.linalg.norm(vertices - baseline, axis=-1) / height
    feet = {}
    for name, mask in masks.items():
        sole = vertices[:, mask]
        target = truth[:, mask]
        center = sole.mean(1)
        support = sorted({f for a, b in STANCES[name]["intervals"] for f in range(a, b + 1)})
        slips = []
        for a, b in STANCES[name]["intervals"]:
            t = np.arange(a, b + 1)
            residual = center[t, 1] - belt_per_frame * t
            slips.append(float(np.ptp(residual)))
        feet[name] = {
            "sole_vertices": int(mask.sum()),
            "all_frame_min_z": float(sole[:, :, 2].min()),
            "support_min_z": float(sole[support, :, 2].min()),
            "support_negative_depth_rms": float(np.sqrt(np.mean(np.minimum(sole[support, :, 2], 0) ** 2))),
            "dense_target_support_min_z": float(target[support, :, 2].min()),
            "stance_belt_residual_span_by_interval": slips,
            "source_target_p95_over_height": float(np.percentile(error[:, mask], 95)),
            "baseline_delta_p95_over_height": float(np.percentile(base_error[:, mask], 95)),
        }
    return {
        "surface_p95_over_height": float(np.percentile(error, 95)),
        "surface_rms_over_height": float(np.sqrt(np.mean(error ** 2))),
        "surface_max_over_height": float(error.max()),
        "all_mesh_min_z": float(vertices[:, :, 2].min()),
        "all_mesh_baseline_delta_p95_over_height": float(np.percentile(base_error, 95)),
        "feet": feet,
        "edge_ratio": edge_metrics(vertices, rig),
    }


def main():
    start = time.time()
    OUT.mkdir(exist_ok=False)
    rig = load_rig(CASE / "skintokens/rig-data.npz")
    saved = np.load(CASE / "fit/motion.npz")
    fitted = np.load(CASE / "fit/evaluated.npz")
    baseline = fitted["vertices"].astype(np.float64)
    truth = fitted["target"].astype(np.float64)
    frame_count, vertex_count, _ = baseline.shape
    assert frame_count == 31 and vertex_count == len(rig.verts_world)
    masks = {}
    for name, (side, fore) in FOOT_QUADRANTS.items():
        masks[name] = ((rig.verts_world[:, 0] * side > .03)
                       & (rig.verts_world[:, 1] * fore > .03)
                       & (rig.verts_world[:, 2] < .02))
        assert masks[name].sum() >= 20, (name, masks[name].sum())

    # A rough belt speed for interpreting stance drift, not a motion constraint.
    # Each interval's y displacement is measured on the same original-topology sole.
    slopes = []
    for name in ("front_left", "hind_left"):
        center_y = baseline[:, masks[name], 1].mean(1)
        for a, b in STANCES[name]["intervals"]:
            if b - a >= 2:
                slopes.append(float(np.median(np.diff(center_y[a:b + 1]))))
    belt = float(np.median(slopes))
    # Source/mesh forward is -Y; positive sole y during support is backward.

    torch.set_num_threads(4)
    dtype = torch.float64
    ten = lambda x: torch.tensor(x, dtype=dtype)
    heads = ten(rig.heads)
    weights = ten(rig.weights)
    offsets = weights[:, :, None] * (ten(rig.verts_arm)[:, None] - heads[None])
    base_angles = ten(saved["angles"])
    root_np = saved["root"].copy()
    root_np[0] = 0  # Original fit masks the unobservable first root parameter.
    root = ten(root_np)
    target = ten(truth)
    h = float(np.ptp(rig.verts_world[:, 2]))
    index = torch.tensor(LEG_BONES, dtype=torch.long)
    delta_cap = ten(np.deg2rad(np.full(len(LEG_BONES), 18.0)))
    params = torch.nn.Parameter(torch.zeros(frame_count, len(LEG_BONES), dtype=dtype))
    frame_mask = ten(np.r_[0, np.ones(frame_count - 1)])
    # Confidence scales the inferred support prior; no fixed-world foot lock.
    support_masks = {}
    for name in STANCES:
        s = np.zeros(frame_count)
        for a, b in STANCES[name]["intervals"]:
            s[a:b + 1] = STANCES[name]["confidence"] * FLOOR_PRIOR_WEIGHT.get(name, 1.0)
        support_masks[name] = ten(s)

    def evaluate():
        delta = torch.tanh(params) * delta_cap[None] * frame_mask[:, None]
        change = torch.zeros_like(base_angles)
        change[:, index, 0] = delta
        angles = base_angles + change
        a, b, c = angles.unbind(-1)
        cx, sx = a.cos(), a.sin()
        cy, sy = b.cos(), b.sin()
        cz, sz = c.cos(), c.sin()
        zero, one = torch.zeros_like(a), torch.ones_like(a)
        rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).reshape(frame_count, rig.n_bones, 3, 3)
        ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(frame_count, rig.n_bones, 3, 3)
        rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).reshape(frame_count, rig.n_bones, 3, 3)
        local = rz @ ry @ rx
        rotation, position = [], []
        for j, parent in enumerate(rig.parents):
            if parent < 0:
                rotation.append(local[:, j])
                position.append(heads[j] + root)
            else:
                rotation.append(rotation[parent] @ local[:, j])
                position.append(position[parent] + torch.einsum("fij,j->fi", rotation[parent], heads[j] - heads[parent]))
        rotation, position = torch.stack(rotation, 1), torch.stack(position, 1)
        pred = torch.einsum("fbij,vbj->fvi", rotation, offsets) + torch.einsum("vb,fbi->fvi", weights, position)
        return delta, angles, rotation, position, pred

    with torch.no_grad():
        _, _, _, _, check = evaluate()
        assert np.max(np.abs(check.numpy() - baseline)) < 2e-6

    solver = torch.optim.LBFGS([params], lr=.6, max_iter=120, max_eval=170,
                               history_size=18, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-10, tolerance_change=1e-12)
    calls = 0

    def closure():
        nonlocal calls
        solver.zero_grad()
        delta, _, _, _, pred = evaluate()
        source_term = (((pred - target) / h) ** 2).mean()
        floor_term = torch.zeros((), dtype=dtype)
        for name, mask in masks.items():
            low = torch.relu(-pred[:, mask, 2] / h)
            floor_term += (support_masks[name][:, None] * low.square()).mean()
        floor_term /= len(masks)
        smooth = ((delta[2:] - 2 * delta[1:-1] + delta[:-2]) ** 2).mean()
        # This is one fixed hypothesis: local X-axis leg articulation, source
        # preservation and a soft floor constraint only during marked support.
        loss = source_term + .50 * floor_term + .0006 * delta.square().mean() + .003 * smooth
        loss.backward()
        calls += 1
        return loss

    solver.step(closure)
    with torch.no_grad():
        delta, angles, rotation, position, pred = evaluate()
        new = pred.numpy()
        angle_np, rot_np, pos_np, delta_np = angles.numpy(), rotation.numpy(), position.numpy(), delta.numpy()
    before = metrics(baseline, baseline, truth, rig, masks, belt)
    after = metrics(new, baseline, truth, rig, masks, belt)
    report = {
        "hypothesis": "Targeted follow-up: reduce near-hind floor prior because the dense target contradicts the uncalibrated rest-mesh floor; all other constraints frozen",
        "floor_prior_weight_override": FLOOR_PRIOR_WEIGHT,
        "candidate_status": "diagnostic_pending_visual_and_engine_review",
        "source_visible_stance_hypotheses": STANCES,
        "in_place_motion": True,
        "treadmill_belt_y_per_6fps_frame": belt,
        "treadmill_belt_y_per_second": belt * 6,
        "belt_status": "estimated from visible-leg low phases, not calibrated from source ground; no hoof world lock imposed",
        "inferred_floor_z": 0.0,
        "floor_status": "normalized original-mesh sole; uncalibrated against source video",
        "before": before, "after": after,
        "max_joint_delta_degrees": float(np.rad2deg(np.abs(delta_np).max())),
        "solver_calls": calls, "elapsed_seconds": time.time() - start,
        "hashes": {str(p.relative_to(ROOT)): sha(p) for p in [CASE / "fit/motion.npz", CASE / "fit/evaluated.npz", CASE / "skintokens/rig-data.npz", Path(__file__)]},
    }
    np.savez_compressed(OUT / "motion.npz", R=rot_np, position=pos_np, angles=angle_np,
                        root=saved["root"], frames=saved["frames"], fps=saved["fps"])
    np.savez_compressed(OUT / "evaluated.npz", vertices=new, target=truth,
                        faces=rig.faces, frames=saved["frames"], fps=saved["fps"])
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"before": before, "after": after,
                      "max_joint_delta_degrees": report["max_joint_delta_degrees"],
                      "solver_calls": calls, "elapsed_seconds": report["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
