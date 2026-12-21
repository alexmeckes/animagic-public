"""One bounded floor-support pass on the fitted boar's root height."""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "experiments/out/boar_walk"
BASE = CASE / "fit"
OUT = CASE / "fit-assisted"
OUT.mkdir(exist_ok=False)
source = np.load(BASE / "motion.npz")
evaluated = np.load(BASE / "evaluated.npz")
vertices = evaluated["vertices"].copy()
floor_error = np.maximum(0, -vertices[:, :, 2].min(axis=1))
smooth = gaussian_filter1d(floor_error, .7, mode="nearest")
lift = np.maximum(floor_error, smooth)
lift[0] = 0
assert lift.max() < .035
vertices[:, :, 2] += lift[:, None]
position = source["position"].copy()
position[:, :, 2] += lift[:, None]
root = source["root"].copy()
root[:, 2] += lift
np.savez_compressed(OUT / "motion.npz", R=source["R"], position=position,
                    angles=source["angles"], root=root, frames=source["frames"], fps=6)
np.savez_compressed(OUT / "evaluated.npz", vertices=vertices,
                    target=evaluated["target"], faces=evaluated["faces"], frames=source["frames"], fps=6)
height = float(np.ptp(np.load(CASE / "original-mesh.npz")["vertices"][:, 2]))
baseline_error = np.linalg.norm(evaluated["vertices"] - evaluated["target"], axis=-1) / height
new_error = np.linalg.norm(vertices - evaluated["target"], axis=-1) / height
metrics = {
    "scope": "One agent-assisted root-height pass; joint angles, skin and hierarchy frozen",
    "ground_z": 0, "frames": 31, "fps": 6,
    "root_lift_max": float(lift.max()), "root_lift_p95": float(np.percentile(lift, 95)),
    "original_min_z": float(evaluated["vertices"][:, :, 2].min()),
    "assisted_min_z": float(vertices[:, :, 2].min()),
    "baseline_surface_p95_over_height": float(np.percentile(baseline_error, 95)),
    "assisted_surface_p95_over_height": float(np.percentile(new_error, 95)),
    "lift_acceleration_max_per_native_frame": float(np.abs(np.diff(lift, n=2)).max()),
    "source_and_contact_limits": "Z=0 comes from the normalized original mesh. No independently tracked hoof contact phases; zero penetration does not prove planted feet or a seamless cycle.",
    "hashes": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in [BASE / "motion.npz", BASE / "evaluated.npz", Path(__file__)]},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics, indent=2))
