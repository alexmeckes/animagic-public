"""One bounded periodic cycle from two reviewed steady gait periods."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig

CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "cycle"
OUT.mkdir(exist_ok=False)
rig = load_rig(CASE / "skintokens/rig-data.npz")
source = np.load(CASE / "fit/motion.npz")
original = np.load(CASE / "fit/evaluated.npz")["vertices"]
start, period = 6, 10
# The same 10-frame gait phase is visible twice in the steady middle section.
angles = (source["angles"][start:start + period] + source["angles"][start + period:start + 2 * period]) / 2
root = (source["root"][start:start + period] + source["root"][start + period:start + 2 * period]) / 2
angles = gaussian_filter1d(angles, .45, axis=0, mode="wrap")
root = gaussian_filter1d(root, .45, axis=0, mode="wrap")
angles = np.concatenate([angles, angles[:1]])
root = np.concatenate([root, root[:1]])
rotations = []
positions = []
for frame in range(period + 1):
    frame_rotations, frame_positions = [], []
    for j, parent in enumerate(rig.parents):
        local = Rotation.from_euler("xyz", angles[frame, j]).as_matrix()
        if parent < 0:
            frame_rotations.append(local)
            frame_positions.append(rig.heads[j] + root[frame])
        else:
            frame_rotations.append(frame_rotations[parent] @ local)
            frame_positions.append(frame_positions[parent] + frame_rotations[parent] @ (rig.heads[j] - rig.heads[parent]))
    rotations.append(frame_rotations)
    positions.append(frame_positions)
rotations = np.asarray(rotations)
positions = np.asarray(positions)
vertices = np.zeros((period + 1, len(rig.verts_arm), 3))
for j in range(rig.n_bones):
    vertices += rig.weights[None, :, j, None] * (
        np.einsum("fij,vj->fvi", rotations[:, j], rig.verts_arm - rig.heads[j]) + positions[:, j, None])
vertices = rig.arm_to_world(vertices)
assert np.abs(vertices[0] - vertices[-1]).max() < 1e-9
height = float(np.ptp(rig.verts_world[:, 2]))
fit_delta = np.linalg.norm(np.concatenate([vertices[:-1], vertices[:-1]]) - original[start:start + 2 * period], axis=-1) / height
step = np.linalg.norm(np.diff(vertices, axis=0), axis=-1)
acceleration = np.linalg.norm(np.diff(np.concatenate([vertices[-2:-1], vertices, vertices[1:2]]), n=2, axis=0), axis=-1)
report = {
    "representation": "Derived periodic 28-bone SkinTokens game walk; original skin and fixed bone lengths",
    "source_frames": [start, start + 2 * period - 1], "period_frames": period,
    "period_seconds": period / 6, "native_fps": 6,
    "source_fit_p95_over_height": float(np.percentile(fit_delta, 95)),
    "source_fit_max_over_height": float(fit_delta.max()),
    "cycle_endpoint_max_error": float(np.abs(vertices[0] - vertices[-1]).max()),
    "closing_step_p95": float(np.percentile(step[-1], 95)),
    "typical_step_p95": float(np.percentile(step[:-1], 95)),
    "closing_acceleration_p95": float(np.percentile(acceleration[0], 95)),
    "interior_acceleration_p95": float(np.percentile(acceleration[1:-1], 95)),
    "surface_min_z": float(vertices[:, :, 2].min()),
    "limits": "Periodic phase averaging and smoothing are gameplay edits. Gait timing is inferred from one AI clip; support and floor penetration still need independent review.",
    "hashes": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in [CASE / "fit/motion.npz", CASE / "fit/evaluated.npz", Path(__file__)]},
}
np.savez_compressed(OUT / "motion.npz", R=rotations, position=positions, angles=angles, root=root, frames=np.arange(period + 1), fps=6)
np.savez_compressed(OUT / "evaluated.npz", vertices=vertices, faces=rig.faces, frames=np.arange(period + 1), fps=6)
(OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k not in ("hashes", "limits")}, indent=2))
