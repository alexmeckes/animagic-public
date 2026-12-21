"""Measure frozen bone export candidate by limb, floor, and seam."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig

CASE = ROOT / "experiments/out/boar_walk"
rig = load_rig(CASE / "skintokens/rig-data.npz")
fit = np.load(CASE / "fit/evaluated.npz")
v, target = fit["vertices"], fit["target"]
height = float(np.ptp(rig.verts_world[:, 2]))
regions = {}
for name, side, fore in [
    ("front_right", -1, -1), ("front_left", 1, -1),
    ("hind_left", 1, 1), ("hind_right", -1, 1),
]:
    mask = (rig.verts_world[:, 0] * side > .03) & (rig.verts_world[:, 1] * fore > .03) & (rig.verts_world[:, 2] < .15)
    assert mask.sum() > 100
    error = np.linalg.norm(v[:, mask] - target[:, mask], axis=-1) / height
    regions[name] = {
        "vertices": int(mask.sum()),
        "surface_error_p95_over_height": float(np.percentile(error, 95)),
        "surface_error_max_over_height": float(error.max()),
        "min_exported_z": float(v[:, mask, 2].min()),
        "hoof_center_path_range_y": float(np.ptp(v[:, mask].mean(1)[:, 1])),
    }
edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]], rig.faces[:, [2, 0]]]), axis=1), axis=0)
rest = np.linalg.norm(rig.verts_world[edges[:, 0]] - rig.verts_world[edges[:, 1]], axis=1)
valid = rest > 1e-7
edges, rest = edges[valid], rest[valid]
ratio = np.linalg.norm(v[:, edges[:, 0]] - v[:, edges[:, 1]], axis=-1) / rest
seam = np.linalg.norm(v[0] - v[-1], axis=-1)
seam_velocity = np.linalg.norm((v[1] - v[0]) - (v[-1] - v[-2]), axis=-1)
report = {
    "representation": "Original textured boar with 28 animated SkinTokens bones, zero morph targets",
    "limbs": regions,
    "skin_edge_ratio_p01_p99": np.percentile(ratio, [1, 99]).tolist(),
    "skin_edge_ratio_max": float(ratio.max()),
    "surface_min_z": float(v[:, :, 2].min()),
    "seam_position_p95": float(np.percentile(seam, 95)),
    "seam_velocity_p95_per_sixth_second": float(np.percentile(seam_velocity, 95)),
    "loop_qualified": False,
    "visual_review": {
        "reviewer": "Codex agent", "views": ["source", "opposite"],
        "frames_per_view": 31,
        "observation": "Recognizable stable boar body/head/tail and four alternating legs across ordered renders. Hoof tips and ground support remain imperfect; the full clip has an opening hold and does not close as a walk loop.",
        "limits": "Ordered frames and rendered playback do not prove anatomical hoof rigidity, physics, collision, or source-true hidden-side contact.",
    },
    "bounded_finish": {
        "trial": "fit-assisted root-height correction",
        "decision": "rejected: solved floor penetration by moving whole body away from inferred dense target",
        "original_p95_over_height": json.loads((CASE / "fit-assisted/metrics.json").read_text())["baseline_surface_p95_over_height"],
        "trial_p95_over_height": json.loads((CASE / "fit-assisted/metrics.json").read_text())["assisted_surface_p95_over_height"],
    },
    "user_acceptance": None,
    "hashes": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in [CASE / "boar-walk-rigged.glb", CASE / "fit/motion.npz", CASE / "dense/candidate.npz", CASE / "source.mp4", CASE / "delivery/roundtrip.json", CASE / "godot_check/parity.json"]},
}
(CASE / "delivery/audit.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k not in ("hashes", "visual_review")}, indent=2))
