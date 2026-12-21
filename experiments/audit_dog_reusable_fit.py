"""Compare the saved dog fit with the reusable fit using the original paw gates.

Read-only for the source rig, original mesh, both evaluated fits, and protocol.
Writes one deterministic diagnostic JSON in the reusable fit's own directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig  # noqa: E402

BASE = ROOT / "experiments/out/dog_actionmesh"
RIG = BASE / "skintokens/rig_data.npz"
ORIGINAL = BASE / "original-mesh.npz"
PROTOCOL = BASE / "skintokens/fit/protocol.json"
SAVED = BASE / "skintokens/fit/evaluated.npz"
REUSABLE = BASE / "generic-skin-fit-regression/evaluated.npz"
OUTPUT = BASE / "generic-skin-fit-regression/diagnostics.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_evaluation(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return data["vertices"].astype(np.float64), data["target"].astype(np.float64)


def measure(vertices: np.ndarray, target: np.ndarray, rest: np.ndarray, height: float) -> dict:
    errors = np.linalg.norm(vertices - target, axis=-1) / height
    paws = {}
    for side, side_sign in (("left", 1), ("right", -1)):
        for limb, fore_aft_sign in (("front", -1), ("hind", 1)):
            region = ((rest[:, 0] * side_sign > 0.025)
                      & (rest[:, 1] * fore_aft_sign > 0.06)
                      & (rest[:, 2] < 0.06))
            if not region.any():
                raise ValueError(f"Empty paw region: {limb}_{side}")
            source_center = target[:, region].mean(axis=1)
            fitted_center = vertices[:, region].mean(axis=1)
            paws[f"{limb}_{side}"] = {
                "vertices": int(region.sum()),
                "center_p95_over_height": float(np.percentile(
                    np.linalg.norm(source_center - fitted_center, axis=1) / height, 95)),
                "stride_ratio": float(np.ptp(fitted_center[:, 1]) / max(np.ptp(source_center[:, 1]), 1e-8)),
            }
    return {
        "surface_p95_after_opening_over_height": float(np.percentile(errors[1:], 95)),
        "surface_rms_after_opening_over_height": float(np.sqrt(np.mean(errors[1:] ** 2))),
        "surface_p95_all_frames_over_height": float(np.percentile(errors, 95)),
        "paws": paws,
    }


def main() -> None:
    rig = load_rig(RIG)
    with np.load(ORIGINAL, allow_pickle=False) as data:
        height = float(np.ptp(data["vertices"][:, 2]))
    old_vertices, old_target = read_evaluation(SAVED)
    new_vertices, new_target = read_evaluation(REUSABLE)
    if old_vertices.shape != new_vertices.shape or old_target.shape != new_target.shape:
        raise ValueError("Saved and reusable evaluations have different shapes")
    if old_vertices.shape != old_target.shape or new_vertices.shape[1:] != rig.verts_world.shape:
        raise ValueError("Evaluation does not match its target or the SkinTokens rest mesh")
    target_max_gap = float(np.linalg.norm(old_target - new_target, axis=-1).max())
    if target_max_gap > 1e-6:
        raise ValueError(f"Saved and reusable targets differ: {target_max_gap}")
    gates = json.loads(PROTOCOL.read_text())["gates"]
    comparisons = {
        "saved": measure(old_vertices, old_target, rig.verts_world, height),
        "reusable": measure(new_vertices, new_target, rig.verts_world, height),
    }
    report = {
        "purpose": "Saved-dog development regression; same inferred dense target, not held-out truth",
        "frames": int(old_vertices.shape[0]),
        "rig_vertices": int(old_vertices.shape[1]),
        "height": height,
        "target_max_gap": target_max_gap,
        "protocol_gates": gates,
        "comparisons": comparisons,
        "source_sha256": {str(path.relative_to(ROOT)): sha(path)
                          for path in (RIG, ORIGINAL, PROTOCOL, SAVED, REUSABLE)},
    }
    content = json.dumps(report, indent=2) + "\n"
    if OUTPUT.exists():
        if OUTPUT.read_text() != content:
            raise FileExistsError(f"Existing diagnostics differ; refusing to overwrite {OUTPUT}")
    else:
        OUTPUT.write_text(content)
    print(json.dumps({
        "output": str(OUTPUT.relative_to(ROOT)),
        "target_max_gap": target_max_gap,
        "saved_surface_p95_after_opening": comparisons["saved"]["surface_p95_after_opening_over_height"],
        "reusable_surface_p95_after_opening": comparisons["reusable"]["surface_p95_after_opening_over_height"],
    }, indent=2))


if __name__ == "__main__":
    main()
