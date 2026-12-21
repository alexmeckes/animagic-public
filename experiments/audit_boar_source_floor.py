"""Read-only stagewise floor diagnostic for the saved boar case.

The output is a geometry audit against the original mesh's z=0 sole. It does
not estimate a floor, camera, contact events, or treadmill speed from video.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "analysis/source-floor-audit.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def foot_masks(opening: np.ndarray, upper_z: float) -> dict[str, np.ndarray]:
    # Deliberately case-specific quadrants; these are diagnostic regions, not
    # anatomically validated vertex labels or contact observations.
    return {
        f"{part}_{side}": (
            (opening[:, 0] * side_sign > 0.045)
            & (opening[:, 1] * part_sign > 0.05)
            & (opening[:, 2] < upper_z)
        )
        for part, part_sign in (("front", -1), ("hind", 1))
        for side, side_sign in (("near", 1), ("far", -1))
    }


def stage(values: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    per_frame_min = values[:, :, 2].min(axis=1)
    feet = {}
    for name, mask in masks.items():
        z = values[:, mask, 2].min(axis=1)
        feet[name] = {
            "diagnostic_vertices": int(mask.sum()),
            "opening_min_z": float(z[0]),
            "lowest_z": float(z.min()),
            "lowest_frame": int(z.argmin()),
            "frames_below_minus_0_005": int((z < -0.005).sum()),
        }
    return {
        "opening_min_z": float(per_frame_min[0]),
        "lowest_z": float(per_frame_min.min()),
        "lowest_frame": int(per_frame_min.argmin()),
        "frame_min_z_percentiles": np.percentile(per_frame_min, [0, 25, 50, 75, 100]).tolist(),
        "feet": feet,
    }


def main() -> None:
    original_path = CASE / "original-mesh.npz"
    raw_path = CASE / "recovery/aligned.npz"
    dense_path = CASE / "dense/candidate.npz"
    fit_path = CASE / "fit/evaluated.npz"
    registration_path = CASE / "recovery/registration.json"
    original = np.load(original_path)["vertices"]
    raw = np.load(raw_path)["vertices"]
    dense = np.load(dense_path)["vertices"]
    fit = np.load(fit_path)["vertices"]
    assert raw.shape[0] == dense.shape[0] == fit.shape[0] == 31
    assert np.isfinite(original).all() and np.isfinite(raw).all()
    assert np.isfinite(dense).all() and np.isfinite(fit).all()
    normalized_height = float(np.ptp(original[:, 2]))
    rest_masks = foot_masks(original, upper_z=0.08)
    raw_masks = foot_masks(raw[0], upper_z=0.12)
    registration = json.loads(registration_path.read_text())["selected"]
    report = {
        "status": "diagnostic_only_no_calibrated_source_floor_or_belt",
        "normalized_body_height": normalized_height,
        "rest_floor_prior_z": float(original[:, 2].min()),
        "rest_foot_min_z": {name: float(original[mask, 2].min()) for name, mask in rest_masks.items()},
        "opening_only_3d_similarity_registration": {
            "scale": registration["scale"],
            "translation": registration["translation"],
            "p95_distance": registration["p95"],
        },
        "stages": {
            "actionmesh_aligned": stage(raw, raw_masks),
            "original_topology_dense_transfer": stage(dense, rest_masks),
            "skintokens_joint_fit": stage(fit, rest_masks),
        },
        "region_policy": "Fixed opening XYZ quadrants, z<0.12 raw or z<0.08 original; not source contact labels",
        "input_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (
            original_path, raw_path, dense_path, fit_path, registration_path, CASE / "source.mp4"
        )},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
